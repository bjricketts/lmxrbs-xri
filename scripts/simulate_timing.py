"""Simulate continuous visits for echo timing: band light curves from XRISALIS photons.

For each generic model (``bh``, ``ns``) and orbital phase: ``--n-visits`` visits of
``--visit`` s centred on that phase, each in a different orbit (an independent
realisation of the corona's variability, preset as in the paper). Within a visit the time
axis is continuous: the corona's driver is realised once over the whole visit (plus the
largest delay before it), so the donor's echo of the corona is in the photons, and the
scene is re-rendered every ``--chunk`` s at its own phase as the orbit moves. Photons are
drawn by xrimodel on the array's total effective area (the XRISALIS ARF summed over
baselines) and given detected energies by the XRISALIS RMF. For timing the interferometer
is a photon counter, so positions, baselines and fringes are not simulated.

Only photons with true energies near the two bands are drawn (a band-limited model), in
windows of a few million photons. Kept per visit: counts per ``--dt`` bin in each detected
band (Fe 5.9-7 keV, the continuum band of make_figures.CONT) and per layer (corona,
thermal disc, donor, outer disc), and the driver at the bin centres.

Writes data/timing_<model>.npz (resumable: visits already there are kept). Usage:

    python scripts/simulate_timing.py --models bh ns --n-visits 10 --visit 1e5
"""

from __future__ import annotations

import argparse
import itertools
import time
import warnings
from pathlib import Path

import numpy as np
import xrimodel as xm
from xrisalis import recipes as xr
from xrisalis.simulate import redistribute_rmf

from lmxrbs_xri import MODELS
from lmxrbs_xri.astrometry import band_limited

VAR = {"bh": "broadband", "ns": "high"}  # as paper/make_figures.py
FE, FE_TRUE = (5.9, 7.0), (5.6, 7.3)
CONT = {"bh": ((3.0, 5.0), (2.7, 5.3)), "ns": ((1.0, 4.0), (0.8, 4.3))}
LAYERS = ("corona", "disc_bb", "star", "disc")
DATA = Path(__file__).resolve().parents[1] / "data"
PHOTONS_PER_DRAW = 3e6  # memory: ~100 bytes per drawn photon, with temporaries
warnings.filterwarnings("ignore")


def total_area(arf):
    """The ARF summed over baselines, as an xrimodel effective area."""
    return xm.EffectiveArea.from_bins(arf.energ_lo, arf.energ_hi,
                                      np.sum([r for _, r in arf.per_baseline], axis=0))


def prepared_once(driver, t0, t1):
    """``driver`` realised on [t0, t1] once, and returned as is by every later
    ``prepare`` (xrimodel otherwise re-realises a PSD driver over its whole ``span`` at
    each sampling call: the same light curve, but ~10^7 points each time)."""
    p = driver.prepare(t0, t1)
    p.prepare = lambda a, b: p
    return p


def simulate_visit(t, phase0, visit, bands, su, dt, chunk, seed, rate_hint):
    """One continuous visit of ``visit`` s centred on ``phase0``. Returns counts (n_bands,
    n_layers, n_bins) int32, the driver at bin centres, and updated photon rates per band
    (used to size the sampling windows)."""
    area = total_area(su.arf)
    rng = np.random.default_rng(seed + 1)
    span = (-2.6 * t.scales()["a_light_s"] - 10.0, visit + 10.0)  # > the largest delay
    n_bins = round(visit / dt)
    counts = np.zeros((len(bands), len(LAYERS), n_bins), np.int32)
    period = t.period_days * 86400.0
    drv = None
    for c0 in np.arange(0.0, visit, chunk):
        c1 = min(c0 + chunk, visit)
        ph = (phase0 + (0.5 * (c0 + c1) - 0.5 * visit) / period) % 1.0
        m = t.scene(ph, VAR[t.name], seed=seed, span=span).render()
        key = f"{t.name}_var"
        if drv is None:  # the same realisation for every chunk of the visit
            drv = prepared_once(m.drivers[key], *span)
        m.drivers[key] = drv
        names = [lay.name for lay in m.layers]
        layer_idx = np.array([LAYERS.index(n.removeprefix(f"{t.name}_")) for n in names])
        for b, (band, true_band) in enumerate(bands):
            mb = band_limited(m, *true_band)
            w = PHOTONS_PER_DRAW / rate_hint[b]
            edges = np.linspace(c0, c1, int(np.ceil((c1 - c0) / w)) + 1)
            n_ph = 0
            for a, z in itertools.pairwise(edges):
                p = xm.sample_photons(mb, a, z, area=area, rng=rng)
                _, det, valid = redistribute_rmf(p.energy, su.rmf, rng=rng)
                sel = (det >= band[0]) & (det < band[1])
                tt, lay = p.time[valid][sel], layer_idx[p.layer[valid][sel]]
                k = np.minimum((tt / dt).astype(np.int64), n_bins - 1)
                counts[b] += np.bincount(lay * n_bins + k, minlength=len(LAYERS) * n_bins
                                         ).reshape(len(LAYERS), n_bins).astype(np.int32)
                n_ph += len(p)
            rate_hint[b] = max(n_ph / (c1 - c0), 1.0)
        del m
    tc = (np.arange(n_bins) + 0.5) * dt
    return counts, drv(tc).astype(np.float32), rate_hint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["bh", "ns"])
    ap.add_argument("--phases", nargs="+", type=float, default=[0.0, 0.5])
    ap.add_argument("--n-visits", type=int, default=10, help="visits per phase")
    ap.add_argument("--visit", type=float, default=1e5, help="s per visit")
    ap.add_argument("--chunk", type=float, default=1e4, help="s between re-renders")
    ap.add_argument("--dt", type=float, default=1.0, help="light-curve bin (s)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    su = xr.bundled()
    DATA.mkdir(exist_ok=True)
    for name in args.models:
        t = MODELS[name]
        bands = [(FE, FE_TRUE), CONT[name]]
        out = DATA / f"timing_{name}.npz"
        visits = {}  # (phase, index) -> (counts, driver)
        if out.exists():  # resume: keep the visits already simulated with these settings
            old = np.load(out)
            if (float(old["visit"]) == args.visit and float(old["dt"]) == args.dt
                    and int(old["seed"]) == args.seed):
                for i, (ph, k) in enumerate(old["index"]):
                    visits[(float(ph), int(k))] = (old["counts"][i], old["driver"][i])
        rate_hint = [1e3, 1e4]
        for i, ph0 in enumerate(args.phases):
            for k in range(args.n_visits):
                if (ph0, k) in visits:
                    continue
                t0 = time.time()
                seed = args.seed + 1000 * (name == "ns") + 100 * i + k
                c, d, rate_hint = simulate_visit(t, ph0, args.visit, bands, su, args.dt,
                                                 args.chunk, seed, rate_hint)
                visits[(ph0, k)] = (c, d)
                rates = c.sum(axis=(1, 2)) / args.visit
                print(f"{name} phase {ph0:.3f} visit {k}: Fe {rates[0]:.0f} c/s, continuum "
                      f"{rates[1]:.0f} c/s; {time.time() - t0:.0f} s", flush=True)
                keys = sorted(visits)
                # saved after every visit, so an interrupted run resumes where it stopped
                np.savez_compressed(
                    out, index=np.array(keys), counts=np.array([visits[q][0] for q in keys]),
                    driver=np.array([visits[q][1] for q in keys]), visit=args.visit,
                    dt=args.dt, seed=args.seed, bands=np.array([b for b, _ in bands]),
                    layers=np.array(LAYERS), variability=VAR[name])
        print(f"{name}: {len(visits)} visits in {out}", flush=True)


if __name__ == "__main__":
    main()
