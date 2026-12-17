"""Simulate a spectro-astrometry campaign through XRISALIS, keeping each chunk's phase.

For each target (``grs``, ``cx2``) or generic paper model (``bh``, ``ns``): visits of
``--visit`` s centred on ``--n-phases`` orbital phases. Each visit is simulated in chunks of
``--chunk`` s, each rendered at its own orbital phase (the orbit moves during a visit), with
only Fe-band photons drawn. With ``--phase-grid G`` (default 64) the model is rendered only at
phases j/G, each once, and a chunk between two of them is simulated as the two neighbouring
models with its exposure split in proportion to their closeness, which interpolates the
source linearly in phase; ``--phase-grid 0`` renders every chunk at its own phase. Each chunk's position sums give its own Fe-band offset and
covariance, saved as one row per chunk with the chunk's phase, so the track can be fitted
with each chunk at its own phase (``lmxrbs_xri.astrometry.harmonic_fit``); per-visit values
follow by combining a visit's rows. The continuum (reference) band is not simulated in full
(it has ~50 times the photons): its per-photon precision is measured on a short stretch,
and each chunk's continuum covariance follows from it and the continuum count rate.

Writes data/campaign_<target>_chunks.npz (``format_version`` 2; the older
campaign_<target>.npz hold one row per visit and are not read). Usage:

    python scripts/simulate_campaign.py [--targets grs cx2] [--visit 1e5] [--n-phases 8]
    python scripts/simulate_campaign.py --targets bh ns     # the paper's generic models
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
from xrisalis import evaluate as xe
from xrisalis import generate_photons, redistribute
from xrisalis import recipes as xr
from xrisalis.sources import XrimodelSource

from lmxrbs_xri import MODELS, TARGETS
from lmxrbs_xri.astrometry import band_limited, centroid

FE, FE_TRUE = (5.9, 7.0), (5.6, 7.3)
CONT = {"grs": ((3.0, 5.0), (2.7, 5.3)), "cx2": ((1.0, 4.0), (0.8, 4.3))}
CONT.update(bh=CONT["grs"], ns=CONT["cx2"])
SYSTEMS = {**TARGETS, **MODELS}
DATA = Path(__file__).resolve().parents[1] / "data"
warnings.filterwarnings("ignore")


def sums(model, band, true_band, exposure, setup, seed):
    """Position sums of ``exposure`` s of ``model`` in the detected ``band``, drawing only true
    energies in ``true_band`` (None: ``model`` is already band-limited)."""
    src = model if true_band is None else band_limited(model, *true_band)
    ph = generate_photons(XrimodelSource(src), setup.arf, exposure, seed=seed)
    ev = redistribute(ph, setup.instrument, setup.rmf, seed=seed + 1)
    return xe.position_sums(*xr.visibilities(ev, setup, energy_kev=band,
                                             phase_center=(model.ra, model.dec)))


class PhaseModels:
    """The models a chunk at a given orbital phase is simulated from, rendered once each.

    With ``grid`` > 0, ``at(phase)`` gives the two models at the neighbouring grid phases j/grid
    with weights summing to one (linear in phase; one model on a grid phase). With ``grid`` 0,
    the model at that phase itself. Each entry is (weight, Fe-band model, Fe centroid,
    continuum centroid), the centroids as :func:`lmxrbs_xri.astrometry.centroid`."""

    def __init__(self, system, grid, cont):
        self.system, self.grid, self.cont, self.cache = system, grid, cont, {}

    def _render(self, phase):
        m = self.system.scene(phase).render()
        return band_limited(m, *FE_TRUE), centroid(m, FE), centroid(m, self.cont)

    def at(self, phase):
        phase %= 1.0
        if not self.grid:
            return [(1.0, *self._render(phase))]
        x = phase * self.grid
        j = int(np.floor(x))
        w = x - j
        out = []
        for node, weight in ((j % self.grid, 1.0 - w), ((j + 1) % self.grid, w)):
            if weight > 0:
                if node not in self.cache:
                    self.cache[node] = self._render(node / self.grid)
                out.append((weight, *self.cache[node]))
        return out


def mixed_centroid(parts, which):
    """Count-rate-weighted centroid (East, North, rate) of the weighted models ``parts``;
    ``which`` 2 for the Fe band, 3 for the continuum."""
    rate = np.array([p[0] * p[which][2] for p in parts])
    xy = np.array([p[which][:2] for p in parts])
    return (*(rate @ xy / rate.sum()), float(rate.sum()))


FORMAT_VERSION = 2
COLUMNS = ["visit", "visit_phase", "phase", "exposure", "east", "north", "c_ee", "c_en", "c_ne",
           "c_nn", "n", "fe_east", "fe_north", "cont_east", "cont_north", "fe_rate",
           "cont_c_ee", "cont_c_en", "cont_c_nn"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=["grs", "cx2"])
    ap.add_argument("--visit", type=float, default=1e5)
    ap.add_argument("--n-phases", type=int, default=8)
    ap.add_argument("--chunk", type=float, default=1.25e4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phase-grid", type=int, default=64,
                    help="render the model at this many phases and interpolate (0: every chunk)")
    ap.add_argument("--data", type=Path, default=DATA, help="output directory")
    args = ap.parse_args()
    setup = xr.bundled()
    args.data.mkdir(exist_ok=True)
    n_chunks = int(np.ceil(args.visit / args.chunk))
    dt = args.visit / n_chunks
    for name in args.targets:
        t = SYSTEMS[name]
        cont, cont_true = CONT[name]
        visit_phase = args.visit / (t.period_days * 86400.0)
        phases = np.arange(args.n_phases) / args.n_phases
        out = args.data / f"campaign_{name}_chunks.npz"
        # the continuum band's per-photon covariance, from a short stretch at phase 0
        m = t.scene(0.0).render()
        _, _, c_cov, c_n = xe.position_from_sums(sums(m, cont, cont_true, 200.0, setup, 999))
        c_cov1 = c_cov * c_n
        c_rate = centroid(m, cont)[2]
        # each chunk's continuum covariance (uas^2), from the measured precision and rate
        cont_cov = c_cov1 / (c_rate * dt)
        settings = dict(visit=args.visit, seed=args.seed, chunk=dt, n_phases=args.n_phases,
                        phase_grid=args.phase_grid)
        models = PhaseModels(t, args.phase_grid, cont)
        rows = []
        if out.exists():  # resume: keep the visits already simulated with these settings
            old = np.load(out)
            if int(old["format_version"]) == FORMAT_VERSION and all(
                    k in old and np.isclose(float(old[k]), v) for k, v in settings.items()):
                rows = [tuple(r) for r in old["rows"]]
        for i, ph0 in enumerate(phases):
            if any(int(r[0]) == i for r in rows):
                continue
            t0 = time.time()
            total, new = None, []
            for k in range(n_chunks):
                ph = ph0 + visit_phase * ((k + 0.5) / n_chunks - 0.5)
                parts = models.at(ph)
                s = None
                for p, (w, m, *_) in enumerate(parts):
                    seed = args.seed + 100000 * i + 4 * k + 2 * p
                    sp = sums(m, FE, None, w * dt, setup, seed)
                    s = sp if s is None else xe.add_sums(s, sp)
                total = s if total is None else xe.add_sums(total, s)
                east, north, cov, n = xe.position_from_sums(s)
                fe, co = mixed_centroid(parts, 2), mixed_centroid(parts, 3)
                new.append((i, ph0, ph % 1.0, dt, east, north, *cov.ravel(), n, fe[0], fe[1],
                            co[0], co[1], fe[2], cont_cov[0, 0], cont_cov[0, 1],
                            cont_cov[1, 1]))
            rows += new
            east, north, cov, n = xe.position_from_sums(total)
            fe_c = np.mean([r[11:13] for r in new], 0)
            renders = f"; {len(models.cache)} phases rendered so far" if args.phase_grid else ""
            print(f"{name} visit {i} (phase {ph0:.3f}, {n_chunks} chunks over "
                  f"{visit_phase:.3f} of the orbit): Fe centroid ({east:.3f}, {north:.3f}) "
                  f"+- {np.sqrt(cov[0, 0]):.3f} uas from {n} photons; model "
                  f"({fe_c[0]:.3f}, {fe_c[1]:.3f}); {time.time() - t0:.0f} s{renders}", flush=True)
            # saved after every visit, so an interrupted run resumes where it stopped
            np.savez(out, rows=np.array(sorted(rows)), format_version=FORMAT_VERSION,
                     **settings, cont_sigma1=np.sqrt(np.diag(c_cov1)), cont_cov1=c_cov1,
                     cont_rate=c_rate, columns=np.array(COLUMNS))
        print(f"{name}: {len(rows)} chunks of {len(rows) // n_chunks} visits in {out}",
              flush=True)


if __name__ == "__main__":
    main()
