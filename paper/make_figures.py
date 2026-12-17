"""Make the paper's figures (PDF) and the numbers quoted in its text, for the generic models.

Run from the repository root:

    python paper/make_figures.py                      # everything that needs no campaign
    python scripts/simulate_campaign.py --targets bh ns   # ~25 min: the 8 x 100 ks campaigns
    python paper/make_figures.py --stages campaign numbers
    # ~1.5 h together: the campaigns at the forecast exposures (scaling figure, numbers)
    python scripts/simulate_campaign.py --targets bh --visit 3.72e5 --data data/forecast
    python scripts/simulate_campaign.py --targets ns --visit 6.27e5 --data data/forecast
    python scripts/simulate_timing.py --models bh --n-visits 10 --visit 1e5   # ~2 h
    python paper/make_figures.py --stages campaign scaling timing numbers

Stages (default: all; ``campaign`` is skipped until data/campaign_{bh,ns}_chunks.npz exist):

* ``spectra``  Fig. spectra: the models' spectral components and the bundled ARF
* ``orbit``    renders both models at 16 phases (the slow part, ~minutes per render) and
               caches the reflection fractions, delays and Fe-band/continuum centroids in
               paper/figures/orbit.npz; Figs donor_reflection_delay and centroid_track
* ``images``   Fig. images_bh_model: the BH model at phase 0.5, its XRISALIS
               reconstructions and the model convolved with the dirty beam (memory-hungry)
* ``sigma1``   the per-photon position precision per band (Table 3), averaged over six
               photon realisations, cached in sigma1.npz
* ``campaign`` Fig. campaign, from data/campaign_{bh,ns}_chunks.npz: a first-harmonic fit
               of the Fe-band minus continuum offsets, each 12.5 ks chunk at its own phase
* ``scaling``  Fig. scaling: the forecast error of the first harmonic against detected
               Fe-band photons (with the simulated campaigns), and the exposure for S/N 3
               against the binary's angular separation, moving each model in distance
* ``timing``   Fig. timing: CCFs of the simulated visits in data/timing_{bh,ns}.npz
               (scripts/simulate_timing.py) against the analytic prediction, and the
               exposure that detects the donor's echo (a model with visits at one phase only
               is skipped)
* ``numbers``  paper/figures/numbers.txt: every number the text and tables quote, with the
               harmonic forecast and the loss from fitting one phase per visit

``--replot`` redraws the orbit figures from the cache without rendering.
The figures carry no titles; panels are labelled inside the axes.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xrimodel as xm  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from xrimodel.engine import build_spectrum  # noqa: E402

from lmxrbs_xri import BH_MODEL, NS_MODEL  # noqa: E402
from lmxrbs_xri.astrometry import (
    centroid,
    fold_fit,
    harmonic_ellipse,
    harmonic_fit,
    harmonic_sigma,
    harmonic_snr,
    harmonic_track,
    model_harmonics,
)
from lmxrbs_xri.images import surface_brightness  # noqa: E402

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
DATA = ROOT / "data"
MODELS = (BH_MODEL, NS_MODEL)
COLOUR = {"bh": "C0", "ns": "C3"}
VAR = {"bh": "broadband", "ns": "high"}
FE = (5.9, 7.0)
CONT = {"bh": (3.0, 5.0), "ns": (1.0, 4.0)}  # the BH model is absorbed below ~2 keV
BANDS = [(0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 5.9), (5.9, 7.0), (7.0, 10.0)]
SIGMA1_EXPOSURE = {"bh": 600.0, "ns": 300.0}  # s per realisation of the sigma1 stage
PHASES = np.linspace(0.0, 1.0, 17)[:-1]
PH_IMG = 0.5
N_VISITS, CHUNK = 8, 1.25e4  # visits per campaign; s per chunk, each at its own phase
N_HARM = 1  # harmonics fitted to the campaign (the model's are taken to N_HARM_MODEL)
N_HARM_MODEL = 7  # all a 16-phase orbit cache resolves
N_BINS = 16  # phase bins of the campaign figure, for display only

# MNRAS: text width 508 pt (7.03 in), column 244 pt (3.38 in), 9 pt text, 8 pt captions
FULL, COL = 7.0, 3.35
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "font.family": "serif", "mathtext.fontset": "stix",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.linewidth": 0.6,
    "lines.linewidth": 1.0, "lines.markersize": 3.5,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf", flush=True)


def setup():
    from xrisalis import recipes
    return recipes.bundled()


def area_fn(su):
    return lambda e: np.interp(e, su.arf.energy_mid, su.arf.total, left=0, right=0)


# --------------------------------------------------------------------------- spectra

def fig_spectra(su):
    area = area_fn(su)
    e = xm.energy_grid(0.5, 12.0, 0.02)
    ec = 0.5 * (e[1:] + e[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.5), sharey=True)
    for a, t in zip(ax, MODELS):
        cor, disc = build_spectrum(t.corona, e), build_spectrum(t.disc, e)
        absorb = np.exp(-t.nh_ism * xm.format.spectra.sigma_photoabs(ec))
        a.loglog(ec, ec**2 * cor.values, label="corona")
        a.loglog(ec, ec**2 * disc.values, label="disc + broad Fe line")
        a.loglog(ec, ec**2 * (cor.values + disc.values) * absorb, "k", label="total, absorbed")
        a.set_xlabel("Energy (keV)")
        a.text(0.04, 0.92, t.label, transform=a.transAxes)
        a.set_ylim(1e-3, 30)
        a2 = a.twinx()
        a2.semilogx(ec, area(ec), color="0.6", ls=":")
        a2.set_ylim(0, 2200)
        if a is ax[1]:
            a2.set_ylabel("Effective area, all baselines (cm$^2$)")
        else:
            a2.set_yticklabels([])
    ax[0].set_ylabel(r"$E^2 F_E$ (keV ph s$^{-1}$ cm$^{-2}$)")
    ax[0].legend(frameon=False, loc="lower left")
    fig.tight_layout(w_pad=0.5)
    save(fig, "spectra")


# --------------------------------------------------------------------------- orbit

def run_orbit():
    """Render both models at PHASES; cache the per-phase quantities."""
    out = {}
    for t in MODELS:
        rows = []
        for ph in PHASES:
            m = t.scene(ph, VAR[t.name]).render()
            cor = m.layer(f"{t.name}_corona")
            star, disc = m.layer(f"{t.name}_star"), m.layer(f"{t.name}_disc")
            fe = np.array(FE)
            f_fe = (xm.specmap_projection(star, edges=fe)[0].values[0]
                    / xm.specmap_projection(cor, edges=fe)[0].values[0])
            w = star.maps["NORM"]
            d = star.maps["DELAY"][w > 0]
            c_fe, c_co = centroid(m, FE), centroid(m, CONT[t.name])
            rows.append((ph, star.mean_photon_flux() / cor.mean_photon_flux(), f_fe,
                         np.sum(w * star.maps["DELAY"]) / w.sum(), d.min(), d.max(),
                         disc.mean_photon_flux() / cor.mean_photon_flux(),
                         c_fe[0] - c_co[0], c_fe[1] - c_co[1], c_fe[2], c_co[2],
                         *t.donor_sky(ph)))
            print(f"{t.label} phase {ph:.4f} rendered", flush=True)
            del m
        out[t.name] = np.array(rows)
    np.savez(OUT / "orbit.npz", **out, columns=np.array(
        ["phase", "star/corona", "star/corona Fe", "delay", "delay_min", "delay_max",
         "disc/corona", "dE", "dN", "fe_rate", "cont_rate", "donor_E", "donor_N"]))
    return out


def load_orbit():
    d = np.load(OUT / "orbit.npz")
    return {t.name: d[t.name] for t in MODELS}


def fig_orbit(orbit):
    # donor's reflection and its delay
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.5))
    for t in MODELS:
        r, col = orbit[t.name], COLOUR[t.name]
        ax[0].semilogy(r[:, 0], 100 * r[:, 1], "o-", color=col, label=f"{t.label}, all")
        ax[0].semilogy(r[:, 0], 100 * r[:, 2], "s--", color=col, mfc="none",
                       label=f"{t.label}, {FE[0]}–{FE[1]} keV")
        ax[1].plot(r[:, 0], r[:, 3], "o-", color=col, label=t.label)
        ax[1].fill_between(r[:, 0], r[:, 4], r[:, 5], color=col, alpha=0.2, lw=0)
        pf = np.linspace(0, 1, 200)
        ax[1].plot(pf, t.scales()["a_light_s"]
                   * (1 - np.sin(np.radians(t.inclination)) * np.cos(2 * np.pi * pf)),
                   ":", color=col)
    ax[0].set_xlabel("Orbital phase")
    ax[0].set_ylabel("Donor reflection / corona (per cent)")
    ax[0].legend(frameon=False, fontsize=6.5)
    ax[1].set_xlabel("Orbital phase")
    ax[1].set_ylabel("Delay of the donor's reflection (s)")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    save(fig, "donor_reflection_delay")

    # Fe-band minus continuum centroid
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.7))
    k = int(np.argmin(np.abs(PHASES - 0.5)))
    for t in MODELS:
        r, col = orbit[t.name], COLOUR[t.name]
        ax[0].plot(np.r_[r[:, 7], r[0, 7]], np.r_[r[:, 8], r[0, 8]], "o-", color=col,
                   label=t.label)
        scale = np.hypot(r[k, 7], r[k, 8]) / np.hypot(r[k, 11], r[k, 12])
        ax[0].plot([0, r[k, 11] * scale], [0, r[k, 12] * scale], color="0.6", lw=0.8)
        ax[0].annotate("0.5", (r[k, 7], r[k, 8]), color=col, textcoords="offset points",
                       xytext=(3, 3), fontsize=7)
        ax[1].plot(r[:, 0], np.hypot(r[:, 7], r[:, 8]), "o-", color=col, label=t.label)
    ax[0].plot(0, 0, "+", color="k", ms=8)
    ax[0].invert_xaxis()
    ax[0].set_aspect("equal", adjustable="datalim")
    ax[0].set_xlabel(r"East offset ($\mu$as)")
    ax[0].set_ylabel(r"North offset ($\mu$as)")
    ax[0].legend(frameon=False)
    ax[1].set_xlabel("Orbital phase")
    ax[1].set_ylabel(r"|Fe-band $-$ continuum centroid| ($\mu$as)")
    fig.tight_layout()
    save(fig, "centroid_track")


# --------------------------------------------------------------------------- images

def fig_images():
    from xrisalis import recipes

    t = BH_MODEL
    fov = 0.0012  # arcsec
    exposure = (200.0, 1e5)  # s: all light, donor alone
    reflected = lambda name: name.endswith(("_star", "_disc"))  # noqa: E731
    donor_only = lambda name: name.endswith("_star")  # noqa: E731
    m = t.scene(PH_IMG, VAR[t.name]).render()
    s = t.scales()
    half = 1.3 * (s["donor_offset_uas"] + s["r_donor_uas"])
    zoom = xm.RegularGrid(nx=240, ny=240, scale=2 * half / 240)
    dx, dy = t.donor_sky(PH_IMG)
    fig, ax = plt.subplots(2, 3, figsize=(FULL, 4.15), constrained_layout=True)
    for row, (keep, lab, t_exp) in enumerate(((lambda n: True, "all light", exposure[0]),
                                               (donor_only, "donor alone", exposure[1]))):
        img = surface_brightness(m, zoom, layers=reflected if row == 0 else donor_only)
        v = img.max()
        a = ax[row, 0]
        a.set_facecolor("k")
        im = a.imshow(np.where(img > 0, img, np.nan), origin="lower",
                      extent=[half, -half, -half, half], cmap="magma", norm=LogNorm(v * 1e-5, v))
        a.text(0.04, 0.95, "model: " + ("donor + disc\nreflection" if row == 0
                                        else "donor\nreflection"),
               transform=a.transAxes, color="w", fontsize=6.5, va="top")
        fig.colorbar(im, ax=a, fraction=0.046, label=r"counts s$^{-1}$ $\mu$as$^{-2}$")
        sub = recipes.subset(m, keep)
        obs = recipes.observe(sub, t_exp, fov, seed=10 + row)
        flux = sum(L.mean_photon_flux() for L in sub.layers)
        beam = recipes.dirty_beam(obs, t_exp, total_flux=flux / 3)
        n, pix = obs["image"].shape[0], obs["span"] / obs["image"].shape[0]
        g = xm.RegularGrid(nx=n + 1, ny=n + 1, scale=pix)
        pred = recipes.predicted(recipes.model_image(sub, g), (n + 1) / 2 * pix, obs, beam)
        recipes.show(ax[row, 1], obs, lim=300)
        recipes.show(ax[row, 2], {"image": pred, "span": obs["span"]}, lim=300)
        for a, txt in ((ax[row, 1], f"reconstruction,\n{lab}, {t_exp / 1e3:g} ks"),
                       (ax[row, 2], "model convolved\nwith the dirty beam")):
            a.text(0.04, 0.95, txt, transform=a.transAxes, color="w", fontsize=6.5, va="top")
        del obs, sub
        for a in ax[row]:
            a.plot(0, 0, "+", color="c", ms=8, mew=1.0)
            a.plot(dx, dy, "x", color="lime", ms=6, mew=1.0)
        ax[row, 0].set_ylabel(r"North offset ($\mu$as)")
    for a in ax.ravel():
        a.set_xlabel(r"East offset ($\mu$as)")
    save(fig, "images_bh_model")


# --------------------------------------------------------------------------- sigma1

def run_sigma1(su, n_real=6):
    """Per-photon one-axis precision per band, from ``n_real`` independent realisations.

    One short exposure gives a noisy estimate (about 4 per cent scatter in the Fe band for
    the BH model and 12 per cent for the NS model, whose Fe band has few photons), so the
    stage averages sigma1^2 over realisations. Columns: sigma1 (uas), photons per
    realisation, and the scatter of sigma1 between realisations (uas).
    """
    import xrisalis as xs
    from xrisalis import recipes

    out = {}
    for t in MODELS:
        t_exp = SIGMA1_EXPOSURE[t.name]
        m = t.scene(0.5).render()
        pt = recipes.point_source_like(m, recipes.total_spectrum(m).photon_flux())
        bands = BANDS + [CONT[t.name]]
        s2 = np.full((n_real, len(bands)), np.nan)
        nph = np.zeros((n_real, len(bands)))
        for r in range(n_real):
            ph = xs.generate_photons(xs.XrimodelSource(pt), su.arf, t_exp, seed=1 + r)
            ev = xs.redistribute(ph, su.instrument, su.rmf, seed=101 + r)
            for k, b in enumerate(bands):
                try:
                    _, _, cov, n = recipes.point_position(ev, su, energy_kev=b)
                    s2[r, k], nph[r, k] = 0.5 * np.trace(cov) * n, n
                except (ValueError, np.linalg.LinAlgError):
                    pass
            print(f"{t.label}: sigma1 realisation {r + 1}/{n_real}", flush=True)
            del ev, ph
        out[t.name] = np.column_stack([np.sqrt(np.nanmean(s2, axis=0)), nph.mean(axis=0),
                                       np.nanstd(np.sqrt(s2), axis=0)])
    np.savez(OUT / "sigma1.npz", **out)
    return out


def load_sigma1():
    d = np.load(OUT / "sigma1.npz")
    return {t.name: d[t.name] for t in MODELS}


def detected_fraction(orbit, sigma1, t):
    """Detected over model count rate in the Fe band and the continuum band: (f_fe, f_co).

    The orbit stage's rates (and ``centroid``) count photons by true energy through the ARF,
    but sigma1 is per photon detected in the band, after the RMF has moved photons in and
    out of it. The sigma1 stage's photons per realisation, over its exposure, give the
    detected rate at phase 0.5; the forecasts scale the model rates by this ratio."""
    r, sg, t_exp = orbit[t.name], sigma1[t.name], SIGMA1_EXPOSURE[t.name]
    model = [np.interp(0.5, r[:, 0], r[:, k], period=1.0) for k in (9, 10)]
    return (sg[BANDS.index(FE), 1] / t_exp / model[0], sg[-1, 1] / t_exp / model[1])


def forecast(orbit, sigma1):
    """Exposure per visit (s) for a 3 sigma detection with eight visits."""
    visits = np.geomspace(1e4, 3e6, 200)
    need = {}
    for t in MODELS:
        r = orbit[t.name][::2]
        s_fe, s_co = sigma1[t.name][BANDS.index(FE), 0], sigma1[t.name][-1, 0]
        f_fe, f_co = detected_fraction(orbit, sigma1, t)
        snr = []
        for v in visits:
            covs = [np.eye(2) * (s_fe**2 / (f_fe * ri[9] * v) + s_co**2 / (f_co * ri[10] * v))
                    for ri in r]
            snr.append(1 / fold_fit(np.zeros((len(r), 2)), covs, r[:, 7:9])[1])
        need[t.name] = float(np.interp(3.0, snr, visits))
    return need


def orbit_harmonics(orbit, t, n_harm=N_HARM_MODEL):
    """The model's Fe - continuum track as c, a_k, b_k (``harmonic_fit`` layout)."""
    r = orbit[t.name]
    return model_harmonics(r[:, 0], r[:, 7:9], n_harm)


def campaign_plan(t, visit, n_visits=N_VISITS, chunk=CHUNK):
    """Phases of the chunks of ``n_visits`` visits of ``visit`` s centred on k / n_visits,
    as scripts/simulate_campaign.py lays them out: (chunk phases, s per chunk)."""
    n = int(np.ceil(visit / chunk))
    span = visit / (t.period_days * 86400.0)
    ph = np.arange(n_visits)[:, None] / n_visits + span * ((np.arange(n) + 0.5) / n - 0.5)
    return ph.ravel() % 1.0, visit / n


def harmonic_forecast(orbit, sigma1, visit, t, scale=1.0):
    """Photon-noise forecast of the first-harmonic fit for ``n_visits`` visits of ``visit``
    s, with each chunk at its own phase and with one phase per visit (the visit's centre).

    With one phase per visit the measured offset is the track averaged over the visit, so
    the first harmonic is scaled by sinc(visit / P) and the k-th by sinc(k visit / P).
    Returns the errors on a and b, and the signal-to-noise ratio of the model's first
    harmonic (sqrt of the expected Delta chi^2 against a constant) both ways.

    ``scale`` moves the system to ``scale`` times its distance at fixed luminosity: count
    rates go as scale^-2 and the track (an angle) as 1/scale; sigma1 is per photon and stays
    (the binary is unresolved at any distance)."""
    r = orbit[t.name]
    theta = orbit_harmonics(orbit, t)[:2 * N_HARM + 1] / scale
    sg = sigma1[t.name]
    s1 = [sg[BANDS.index(FE), 0], sg[-1, 0]]
    frac = np.asarray(detected_fraction(orbit, sigma1, t)) / scale**2
    rates = lambda ph: np.column_stack([f * np.interp(ph, r[:, 0], r[:, k], period=1.0)
                                        for f, k in zip(frac, (9, 10))])
    out = {}
    ph, dt = campaign_plan(t, visit)
    sig, fisher = harmonic_sigma(ph, rates(ph), dt, s1, N_HARM)
    out["chunks"] = dict(sigma_a=sig[1].tolist(), sigma_b=sig[2].tolist(),
                         snr=harmonic_snr(theta, fisher, N_HARM))
    ph_v = np.arange(N_VISITS) / N_VISITS
    sig_v, fisher_v = harmonic_sigma(ph_v, rates(ph_v), visit, s1, N_HARM)
    keep = np.sinc(visit / (t.period_days * 86400.0))
    smeared = theta.copy()
    smeared[1:] *= keep
    out["visits"] = dict(sigma_a=sig_v[1].tolist(), sigma_b=sig_v[2].tolist(),
                         snr=harmonic_snr(smeared, fisher_v, N_HARM), amplitude_kept=float(keep))
    out["visit_fraction_of_orbit"] = visit / (t.period_days * 86400.0)
    out["exposure_factor"] = (out["chunks"]["snr"] / out["visits"]["snr"]) ** 2
    return out


def harmonic_need(orbit, sigma1, t, snr=3.0):
    """Exposure per visit (s) at which the model's first harmonic reaches ``snr`` in a
    harmonic fit with each chunk at its own phase."""
    visits = np.geomspace(1e4, 1e7, 120)
    got = [harmonic_forecast(orbit, sigma1, v, t)["chunks"]["snr"] for v in visits]
    return float(np.interp(snr, got, visits))


# --------------------------------------------------------------------------- scaling

SCALE_SNR = 3.0  # first-harmonic S/N the scaling figure asks for
SCALES = np.geomspace(0.3, 4.0, 28)  # distance over the model's distance


def need_total(orbit, sigma1, t, scale=1.0, snr=SCALE_SNR):
    """Total exposure (s, over N_VISITS visits) at which the first harmonic reaches ``snr``,
    with the system at ``scale`` times its distance (fixed luminosity)."""
    from scipy.optimize import brentq

    f = lambda lv: harmonic_forecast(orbit, sigma1, 10.0**lv, t, scale)["chunks"]["snr"] - snr
    guess = np.log10(4e5 * scale**4)  # per visit; the D^4 law from the model's ~0.4 Ms
    lo, hi = guess - 1.5, guess + 1.5
    while f(lo) > 0:
        lo -= 1.0
    while f(hi) < 0:
        hi += 1.0
    return N_VISITS * 10.0 ** brentq(f, lo, hi, xtol=1e-4)


def campaign_points(t):
    """Simulated campaigns of model ``t`` in DATA and DATA/forecast: (detected Fe photons,
    rms error of a and b from the fit, label) for each that exists."""
    out = []
    for sub in ("", "forecast"):
        f = DATA / sub / f"campaign_{t.name}_chunks.npz"
        if not f.exists():
            continue
        d = np.load(f)
        col = {c: k for k, c in enumerate(d["columns"])}
        c = _load_campaign_from(f, t, np.random.default_rng(CAMPAIGN_SEED))
        _, cov, _, _ = harmonic_fit(c["phase"], c["off"], c["covs"], N_HARM)
        sig = np.sqrt(np.diag(cov)).reshape(-1, 2)[1:3]
        amp, err, _, _, _ = fold_fit(c["off"], c["covs"], c["model"])
        out.append((float(d["rows"][:, col["n"]].sum()), float(np.sqrt(np.mean(sig**2))),
                    f"{N_VISITS} x {float(d['visit']) / 1e3:.0f} ks", float(amp), float(err)))
    return out


def run_scaling(orbit, sigma1):
    """The scaling figure's curves: forecast error against photons at the model's distance,
    and the total exposure for S/N 3 against distance (as angular separation)."""
    out = {}
    for t in MODELS:
        r = orbit[t.name]
        theta = orbit_harmonics(orbit, t)[:2 * N_HARM + 1]
        amp = float(np.sqrt(np.sum(theta[1:3] ** 2)))  # |(a, b)|, uas
        rate_fe = detected_fraction(orbit, sigma1, t)[0] * float(np.mean(r[:, 9]))
        visits = np.geomspace(2e3, 2e7, 30)
        sig = []
        for v in visits:
            fc = harmonic_forecast(orbit, sigma1, v, t)["chunks"]
            sig.append(np.sqrt(np.mean(np.square([fc["sigma_a"], fc["sigma_b"]]))))
        n_fe = rate_fe * N_VISITS * visits
        t_need = np.array([need_total(orbit, sigma1, t, sc) for sc in SCALES])
        out[t.name] = dict(
            amp=amp, rate_fe=rate_fe, n_fe=n_fe.tolist(), sigma=list(map(float, sig)),
            # sigma * sqrt(N): the per-photon constant of the first harmonic's error
            k=float(np.median(np.array(sig) * np.sqrt(n_fe))),
            scales=SCALES.tolist(), sep_uas=(t.scales()["a_uas"] / SCALES).tolist(),
            dist_kpc=(t.distance_pc / 1e3 * SCALES).tolist(), t_need=t_need.tolist(),
            slope=float(np.polyfit(np.log(SCALES), np.log(t_need), 1)[0]),
            points=campaign_points(t))
    return out


def fig_scaling(sc):
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.9))
    a = ax[0]
    for t in MODELS:
        s, col = sc[t.name], COLOUR[t.name]
        a.loglog(s["n_fe"], s["sigma"], color=col, label=f"{t.label}, forecast")
        a.axhline(s["amp"] / SCALE_SNR, color=col, ls=":", lw=0.8)
        a.text(1.2e6, s["amp"] / SCALE_SNR * 1.06, 
               f"{t.label} at {t.distance_pc / 1e3:g} kpc: S/N {SCALE_SNR:g}", color=col,
               fontsize=6, va="bottom")
        for k, (n, e, lab, *_) in enumerate(s["points"]):
            a.plot(n, e, "os"[k % 2], color=col, mfc="white" if k else col, ms=4,
                   label=f"{t.label}, simulated {lab}")
    a.set_xlabel("Detected Fe-band photons (5.9–7 keV)")
    a.set_ylabel("Error of $a$, $b$ (one component, $\\mu$as)")
    a.set_xlim(1e6, 1e10)
    a.legend(frameon=False, fontsize=5.5, loc="upper right")
    a = ax[1]
    for t in MODELS:
        s, col = sc[t.name], COLOUR[t.name]
        sep, tn = np.array(s["sep_uas"]), np.array(s["t_need"]) / 1e6
        a.loglog(sep, tn, color=col)
        a.annotate(t.label, (sep[-1], tn[-1]), textcoords="offset points", xytext=(4, 0),
                   fontsize=7, color=col, va="center")
        a.plot(t.scales()["a_uas"], np.interp(1.0, s["scales"], tn), "o", color=col, ms=5)
        for dk in (2, 5, 10, 20):
            sc_k = dk * 1e3 / t.distance_pc
            if SCALES[0] <= sc_k <= SCALES[-1]:
                x, y = t.scales()["a_uas"] / sc_k, np.interp(sc_k, s["scales"], tn)
                a.plot(x, y, "|", color=col, ms=6)
                a.annotate(f"{dk} kpc", (x, y), textcoords="offset points", xytext=(2, 3),
                           fontsize=6, color=col)
    for lev, lab in ((1.0, "1 Ms"), (10.0, "10 Ms")):
        a.axhline(lev, color="0.6", ls=":", lw=0.7, zorder=0)
        a.text(0.99, lev * 1.08, lab, transform=a.get_yaxis_transform(), ha="right",
               fontsize=6, color="0.4")
    a.set_xlabel("Binary separation ($\\mu$as), the model moved in distance")
    a.set_ylabel(f"Total exposure for S/N {SCALE_SNR:g} (Ms)")
    a.text(0.97, 0.96, "fixed luminosity; dots: the models", ha="right", va="top", transform=a.transAxes, fontsize=6)
    fig.tight_layout()
    save(fig, "scaling")


# --------------------------------------------------------------------------- campaign

def load_campaign(t, rng):
    """One model's simulated campaign, one row per chunk: phases, Fe-band minus continuum
    offsets (the continuum's error drawn from its measured covariance), their covariances,
    visit indices and the model's own offset per chunk."""
    return _load_campaign_from(DATA / f"campaign_{t.name}_chunks.npz", t, rng)


def _load_campaign_from(path, t, rng):
    d = np.load(path)
    if int(d["format_version"]) != 2:
        raise ValueError(f"campaign_{t.name}_chunks.npz: format {int(d['format_version'])}")
    col = {c: k for k, c in enumerate(d["columns"])}
    r = d["rows"]
    get = lambda *names: r[:, [col[c] for c in names]]
    cov_fe = get("c_ee", "c_en", "c_ne", "c_nn").reshape(-1, 2, 2)
    cov_co = get("cont_c_ee", "cont_c_en", "cont_c_en", "cont_c_nn").reshape(-1, 2, 2)
    cont = get("cont_east", "cont_north") + np.einsum(
        "ipq,iq->ip", np.linalg.cholesky(cov_co), rng.normal(size=(len(r), 2)))
    return dict(phase=r[:, col["phase"]], visit=r[:, col["visit"]].astype(int),
                off=get("east", "north") - cont, covs=cov_fe + cov_co,
                model=get("fe_east", "fe_north") - get("cont_east", "cont_north"),
                exposure=float(d["visit"]))


def binned(phase, off, covs, n_bins=N_BINS):
    """Inverse-covariance-weighted means of ``off`` in phase bins: (centres, means, covs)
    for the bins that hold data. For display only; the fit uses every chunk."""
    k = np.minimum((phase * n_bins).astype(int), n_bins - 1)
    w = np.linalg.inv(covs)
    out = []
    for b in np.unique(k):
        sel = k == b
        c = np.linalg.inv(w[sel].sum(0))
        out.append((np.average(phase[sel]), c @ np.einsum("ipq,iq->p", w[sel], off[sel]), c))
    return (np.array([o[0] for o in out]), np.array([o[1] for o in out]),
            np.array([o[2] for o in out]))


CAMPAIGN_SEED = 7  # the continuum errors' draw, the same for every model and campaign


def fig_campaign(orbit):
    fits = {}
    fig, ax = plt.subplots(2, 2, figsize=(FULL, 4.2), sharex=True)
    pf = np.linspace(0, 1, 400)
    for j, t in enumerate(MODELS):
        c = load_campaign(t, np.random.default_rng(CAMPAIGN_SEED))
        params, cov, chi2, dof = harmonic_fit(c["phase"], c["off"], c["covs"], N_HARM)
        theta = orbit_harmonics(orbit, t)
        s, ds, _, chi2_fold, dof_fold = fold_fit(c["off"], c["covs"], c["model"])
        ab = slice(2, 6)  # a_1, b_1 in params.ravel()
        fits[t.name] = dict(
            n_chunks=len(c["phase"]), n_visits=int(c["visit"].max()) + 1,
            visit_s=c["exposure"], n_harm=N_HARM, params=params.tolist(),
            sigma=np.sqrt(np.diag(cov)).reshape(-1, 2).tolist(), chi2=chi2, dof=dof,
            ellipse=harmonic_ellipse(params[1], params[2], cov[ab, ab]),
            model_params=theta[:2 * N_HARM + 1].tolist(),
            model_ellipse=harmonic_ellipse(theta[1], theta[2]),
            fold=dict(amplitude=s, error=ds, chi2=chi2_fold, dof=dof_fold))
        # the fit's track and its 1 sigma band (constant removed), and the model's
        basis = np.column_stack([np.zeros_like(pf)] + [f(2 * np.pi * k * pf) for k in
                                 range(1, N_HARM + 1) for f in (np.cos, np.sin)])
        fit_tr = harmonic_track(params, pf) - params[0]
        model_tr = harmonic_track(theta, pf) - theta[0]
        bc, bm, bcov = binned(c["phase"], c["off"] - params[0], c["covs"])
        for i, lab in enumerate(("East", "North")):
            a = ax[i, j]
            idx = np.arange(i, params.size, 2)  # this axis's parameters
            var = np.einsum("pj,jk,pk->p", basis, cov[np.ix_(idx, idx)], basis)
            a.fill_between(pf, fit_tr[:, i] - np.sqrt(var), fit_tr[:, i] + np.sqrt(var),
                           color="C0", alpha=0.2, lw=0)
            a.plot(pf, fit_tr[:, i], color="C0", ls="--", label="first-harmonic fit")
            a.plot(pf, model_tr[:, i], color="C1", label="model")
            a.errorbar(bc, bm[:, i], np.sqrt(bcov[:, i, i]), fmt="o", color="k", ms=3,
                       elinewidth=0.8, label=f"simulated, in {N_BINS} phase bins")
            a.axhline(0, color="0.8", lw=0.6, zorder=0)
            a.set_ylabel(f"Fe $-$ continuum, {lab} ($\\mu$as)")
        ax[0, j].text(0.03, 0.9, t.label, transform=ax[0, j].transAxes)
        ax[1, j].set_xlabel("Orbital phase")
    ax[0, 0].legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    save(fig, "campaign")
    return fits


# --------------------------------------------------------------------------- timing

TIMING_DT = {"bh": 4.0, "ns": 2.0}  # CCF bins (s), as the analytic estimate
TIMING_SEG = (1000.0, 4000.0)  # segment lengths (s); the first is the paper's


def _visit_lightcurves(counts, r, n_seg):
    """(n_visits, n_bands, n_layers, n_bins) -> per band, the visits' light curves rebinned
    by ``r`` and cut to whole segments of ``n_seg`` bins, concatenated, so that no segment
    spans two visits. Also the Fe band's donor-only light curve."""
    lc = counts.sum(axis=2)
    nb = lc.shape[-1] // r // n_seg * n_seg
    re = lc[..., : nb * r].reshape(*lc.shape[:2], nb, r).sum(-1)
    star = counts[:, 0, 2, : nb * r].reshape(-1, nb, r).sum(-1)
    return re[:, 1].ravel(), re[:, 0].ravel(), star.ravel()


def timing_analysis(su):
    """CCFs of the simulated visits (data/timing_<model>.npz) at each phase and their
    linear-response prediction; the echo's amplitude by a matched filter (the predicted
    phase 0.5 minus phase 0 difference), fitted segment by segment so that the correlation
    between lags is in its error; the exposure that detects it."""
    from lmxrbs_xri.timing import band_rates, centroid_lag, predicted_ccf, segment_ccfs

    area = area_fn(su)
    out = {}
    for t in MODELS:
        f = DATA / f"timing_{t.name}.npz"
        if not f.exists():
            continue
        d = np.load(f)
        idx, visit = d["index"], float(d["visit"])
        dt = TIMING_DT[t.name]
        r = round(dt / float(d["dt"]))
        max_lag = int(1.3 * 2 * t.scales()["a_light_s"] / dt)
        de = np.concatenate([[0, 0.5 * dt], np.arange(dt, (max_lag + 2) * dt, dt)])
        v = t.variability[VAR[t.name]]
        phases = sorted({float(p) for p in idx[:, 0]})
        if len(phases) < 2:
            print(f"timing: {t.label} skipped (visits at {len(phases)} phase only)")
            continue
        models = {ph: t.scene(ph, VAR[t.name]).render() for ph in phases}
        res = {"phases": phases, "dt": dt, "seg": {}}
        for seg in TIMING_SEG:
            n_seg = int(seg / dt)
            per = {}
            for ph in phases:
                sel = idx[:, 0] == ph
                x, y, star = _visit_lightcurves(d["counts"][sel], r, n_seg)
                lags, segs = segment_ccfs(x, y, n_seg, max_lag)
                m = models[ph]
                rx = band_rates(m, CONT[t.name], area, de)
                ry = band_rates(m, FE, area, de)
                _, pred = predicted_ccf(v.psd, (rx[0], ry[0]), (rx[1], ry[1]), (rx[2], ry[2]),
                                        (rx[3], ry[3]), dt, n_seg, max_lag)
                # the echo alone: continuum against the Fe band's donor photons
                _, c_star = segment_ccfs(x, star, n_seg, max_lag)
                star_lag = centroid_lag(lags, c_star.mean(0)) * dt
                w = m.layer(f"{t.name}_star").maps["NORM"]
                model_lag = float(np.sum(w * m.layer(f"{t.name}_star").maps["DELAY"]) / w.sum())
                per[ph] = dict(segs=segs, pred=pred, exposure=sel.sum() * visit,
                               n_visits=int(sel.sum()), rate_fe=y.sum() / (y.size * dt),
                               rate_cont=x.sum() / (x.size * dt), star_lag=star_lag,
                               model_delay=model_lag)
            p0, p1 = per[phases[0]], per[phases[-1]]
            tmpl = p1["pred"] - p0["pred"]
            norm = tmpl @ tmpl
            s0, s1 = p0["segs"] @ tmpl / norm, p1["segs"] @ tmpl / norm
            amp = s1.mean() - s0.mean()
            err = np.sqrt(s1.var(ddof=1) / s1.size + s0.var(ddof=1) / s0.size)
            diff = p1["segs"].mean(0) - p0["segs"].mean(0)
            diff_err = np.sqrt(p1["segs"].var(0, ddof=1) / len(p1["segs"])
                               + p0["segs"].var(0, ddof=1) / len(p0["segs"]))
            k = int(np.argmax(tmpl))
            t_phase = min(p0["exposure"], p1["exposure"])
            res["seg"][seg] = dict(
                lags=lags * dt, per=per, diff=diff, diff_err=diff_err, tmpl=tmpl,
                amplitude=float(amp), amplitude_err=float(err),
                exposure_per_phase=float(t_phase),
                # 3 sigma for an echo of the model's size: error scales as T^-1/2
                t3_filter=float(t_phase * (3 * err) ** 2),
                peak_lag=float(lags[k] * dt), peak_pred=float(tmpl[k]),
                peak_sim=float(diff[k]), peak_err=float(diff_err[k]),
                peak_err_100ks=float(diff_err[k] * np.sqrt(t_phase / 1e5)),
                t3_peak=float(t_phase * (3 * diff_err[k] / tmpl[k]) ** 2))
            print(f"{t.label}, {seg:g} s segments: echo amplitude {amp:.2f} +- {err:.2f} "
                  f"(model 1) from {t_phase / 1e3:.0f} ks per phase; 3 sigma needs "
                  f"{res['seg'][seg]['t3_filter'] / 1e6:.2f} Ms per phase", flush=True)
        out[t.name] = res
    return out


def fig_timing(timing):
    seg = TIMING_SEG[0]
    done = [t for t in MODELS if t.name in timing]  # models with visits at two phases
    fig, ax = plt.subplots(2, len(done), figsize=(FULL / 2 * max(len(done), 1.4), 4.2),
                           sharex="col", squeeze=False)
    for j, t in enumerate(done):
        res = timing[t.name]
        s = res["seg"][seg]
        lags = s["lags"]
        for ph, col in zip(res["phases"], ("C0", "C3")):
            p = s["per"][ph]
            c = p["segs"].mean(0)
            e = p["segs"].std(0, ddof=1) / np.sqrt(len(p["segs"]))
            ax[0, j].fill_between(lags, c - e, c + e, color=col, alpha=0.3, lw=0)
            ax[0, j].plot(lags, c, color=col, lw=0.7,
                          label=f"phase {ph:g}, simulated ({p['exposure'] / 1e6:g} Ms)")
            ax[0, j].plot(lags, p["pred"], color="k", ls="--", lw=0.7)
        ax[0, j].plot([], [], color="k", ls="--", lw=0.7, label="analytic")
        # zoom on the shoulder; the zero-lag peak is off scale
        pk = [(float(s["per"][ph]["segs"].mean(0).max()), float(s["per"][ph]["pred"].max()))
              for ph in res["phases"]]
        ax[0, j].set_ylim(-0.03, 0.12)
        ax[0, j].text(0.03, 0.86, "zero-lag peak, off scale:\n" + "\n".join(
            f"phase {ph:g}: {a:.2f} (analytic {b:.2f})" for ph, (a, b) in zip(res["phases"], pk)),
            transform=ax[0, j].transAxes, fontsize=6, va="top")
        a = ax[1, j]
        a.fill_between(lags, s["diff"] - s["diff_err"], s["diff"] + s["diff_err"],
                       color="0.6", alpha=0.5, lw=0)
        a.plot(lags, s["diff"], color="0.3", lw=0.7, label="simulated")
        a.plot(lags, s["tmpl"], color="k", ls="--", label="analytic")
        a.plot(lags, s["amplitude"] * s["tmpl"], color="C1",
               label=f"fit: {s['amplitude']:.2f} $\\pm$ {s['amplitude_err']:.2f} $\\times$ analytic")
        a.axhline(0, color="0.8", lw=0.6)
        a.set_xlabel("Lag of the Fe band (s)")
        ax[0, j].text(0.03, 0.92, f"{t.label}: {CONT[t.name][0]:g}–{CONT[t.name][1]:g} keV "
                      f"vs {FE[0]}–{FE[1]} keV", transform=ax[0, j].transAxes)
        ax[0, j].legend(frameon=False, fontsize=6, loc="center right")
        a.legend(frameon=False, fontsize=6, loc="lower right")
    ax[0, 0].set_ylabel("CCF")
    ax[1, 0].set_ylabel("CCF(0.5) $-$ CCF(0)")
    fig.tight_layout()
    save(fig, "timing")


# --------------------------------------------------------------------------- numbers

def timing_numbers(timing):
    lines, js = [], {}
    for t in MODELS:
        if t.name not in timing:
            continue
        res = timing[t.name]
        js[t.name] = {"dt": res["dt"], "segments": {}}
        for seg, s in res["seg"].items():
            per = {f"{ph:g}": dict(exposure=p["exposure"], n_visits=p["n_visits"],
                                   rate_fe=float(p["rate_fe"]), rate_cont=float(p["rate_cont"]),
                                   donor_echo_lag=float(p["star_lag"]),
                                   donor_model_delay=p["model_delay"])
                   for ph, p in s["per"].items()}
            keys = ("amplitude", "amplitude_err", "exposure_per_phase", "t3_filter",
                    "peak_lag", "peak_pred", "peak_sim", "peak_err", "peak_err_100ks",
                    "t3_peak")
            js[t.name]["segments"][f"{seg:g}"] = {**{k: s[k] for k in keys}, "phases": per}
            lines.append(
                f"{t.label} timing, {seg:g} s segments, {res['dt']:g} s bins, "
                f"{s['exposure_per_phase'] / 1e3:.0f} ks per phase: analytic difference peaks "
                f"{s['peak_pred']:.4f} at {s['peak_lag']:.0f} s, simulated {s['peak_sim']:.4f} "
                f"+- {s['peak_err']:.4f} ({s['peak_err_100ks']:.4f} for 100 ks); echo amplitude "
                f"{s['amplitude']:.2f} +- {s['amplitude_err']:.2f}; 3 sigma needs "
                f"{s['t3_filter'] / 1e6:.2f} Ms per phase (matched filter), "
                f"{s['t3_peak'] / 1e6:.1f} Ms (peak lag alone)")
        s = res["seg"][TIMING_SEG[0]]
        lines.append(f"{t.label} echo check, donor photons only: " + "; ".join(
            f"phase {ph:g} lag {p['star_lag']:.0f} s (model {p['model_delay']:.0f} s)"
            for ph, p in s["per"].items()))
    return lines, js



def write_numbers(orbit, sigma1, fits, scaling=None, timing=None):
    lines, js = [], {}
    for t in MODELS:
        s = t.scales()
        r = orbit[t.name] if orbit else None
        d = {"scales": {k: float(v) for k, v in s.items()}}
        lines.append(f"== {t.label}")
        lines.append(f"a {s['a_uas']:.1f} uas, a/c {s['a_light_s']:.0f} s, donor radius "
                     f"{s['r_donor_uas']:.1f} uas, R_L,1 {s['roche_lobe_compact_uas']:.1f} uas "
                     f"= {s['roche_lobe_compact_rg']:.2e} r_g, R_out {s['disc_out_uas']:.1f} uas")
        if r is not None:
            k = int(np.argmin(np.abs(PHASES - 0.5)))
            shift = np.hypot(r[:, 7], r[:, 8])
            d["orbit"] = dict(star_corona_05=float(r[k, 1]), star_corona_fe_05=float(r[k, 2]),
                              disc_corona=float(r[:, 6].mean()),
                              delay_range=[float(r[:, 3].min()), float(r[:, 3].max())],
                              shift_max=float(shift.max()), shift_min=float(shift.min()),
                              fe_rate=float(r[:, 9].mean()), cont_rate=float(r[:, 10].mean()))
            o = d["orbit"]
            lines.append(f"donor/corona at 0.5: {100 * o['star_corona_05']:.3f}% all, "
                         f"{100 * o['star_corona_fe_05']:.2f}% Fe band; disc/corona "
                         f"{100 * o['disc_corona']:.2f}%")
            lines.append(f"donor echo delay {o['delay_range'][0]:.0f}-{o['delay_range'][1]:.0f} s")
            lines.append(f"Fe - continuum centroid shift {o['shift_min']:.3f}-{o['shift_max']:.3f} "
                         f"uas; rates Fe {o['fe_rate']:.0f}, continuum {o['cont_rate']:.0f} c/s")
        if sigma1 is not None:
            sg = sigma1[t.name]
            keys = [f"{b[0]:g}-{b[1]:g}" for b in BANDS] + ["continuum"]
            d["sigma1"] = {k: float(row[0]) for k, row in zip(keys, sg)}
            if sg.shape[1] > 2:
                d["sigma1_scatter"] = {k: float(row[2]) for k, row in zip(keys, sg)}
                lines.append("sigma1 (uas, +- scatter between realisations): " + ", ".join(
                    f"{k} {row[0]:.0f} +- {row[2]:.0f}" for k, row in zip(keys, sg)))
            else:
                lines.append("sigma1 (uas): " + ", ".join(f"{k} {v:.0f}"
                                                          for k, v in d["sigma1"].items()))
        js[t.name] = d
    if orbit is not None:
        for t in MODELS:
            th = orbit_harmonics(orbit, t)
            amp = np.hypot(*th[1:].reshape(-1, 2, 2).transpose(1, 0, 2)).sum(1)  # |a_k|+|b_k|
            el = harmonic_ellipse(th[1], th[2])
            el_donor = harmonic_ellipse(*model_harmonics(orbit[t.name][:, 0],
                                                         orbit[t.name][:, 11:13], 1)[1:])
            js[t.name]["model_harmonics"] = dict(params=th.tolist(), ellipse=el,
                                                 donor_ellipse=el_donor)
            lines.append(f"{t.label}: model track c ({th[0, 0]:.3f}, {th[0, 1]:.3f}), a1 "
                         f"({th[1, 0]:.3f}, {th[1, 1]:.3f}), b1 ({th[2, 0]:.3f}, "
                         f"{th[2, 1]:.3f}) uas; |a_k|+|b_k| for k = 1-3: "
                         + ", ".join(f"{v:.3f}" for v in amp[:3]))
            lines.append(f"{t.label}: model first-harmonic ellipse {el['major']:.3f} x "
                         f"{el['minor']:.3f} uas, PA {el['pa']:.0f} deg, axis-ratio inclination "
                         f"{el['inclination']:.1f} deg (donor centre: PA {el_donor['pa']:.0f}, "
                         f"{el_donor['inclination']:.1f} deg; true {t.inclination:g})")
    if orbit is not None and sigma1 is not None:
        need = forecast(orbit, sigma1)
        for t in MODELS:
            f_fe, f_co = detected_fraction(orbit, sigma1, t)
            js[t.name]["detected_fraction"] = dict(fe=f_fe, continuum=f_co)
            lines.append(f"{t.label}: detected / model count rate {f_fe:.3f} in {FE[0]}-{FE[1]} "
                         f"keV, {f_co:.3f} in the continuum band (RMF redistribution; the "
                         "forecasts use detected rates)")
            js[t.name]["forecast_per_visit_s"] = need[t.name]
            lines.append(f"{t.label}: 3 sigma needs {need[t.name] / 1e3:.0f} ks per visit, "
                         f"{8 * need[t.name] / 1e6:.1f} Ms in all (template fold, no smearing)")
            h = harmonic_forecast(orbit, sigma1, need[t.name], t)
            h["need_per_visit_s"] = harmonic_need(orbit, sigma1, t)
            js[t.name]["harmonic_forecast"] = h
            lines.append(
                f"{t.label}: at {need[t.name] / 1e3:.0f} ks per visit "
                f"({h['visit_fraction_of_orbit']:.3f} of the orbit), first-harmonic S/N "
                f"{h['chunks']['snr']:.2f} per chunk vs {h['visits']['snr']:.2f} one phase per "
                f"visit (amplitude kept {h['visits']['amplitude_kept']:.3f}, sigma_a East "
                f"{h['chunks']['sigma_a'][0]:.3f} vs {h['visits']['sigma_a'][0]:.3f} uas): "
                f"binning costs a factor {h['exposure_factor']:.2f} in exposure")
            lines.append(f"{t.label}: first harmonic at S/N 3 with per-chunk phases needs "
                         f"{h['need_per_visit_s'] / 1e3:.0f} ks per visit, "
                         f"{N_VISITS * h['need_per_visit_s'] / 1e6:.1f} Ms in all")
    if fits:
        for t in MODELS:
            f = fits[t.name]
            js[t.name]["campaign"] = f
            p, sg, el = np.array(f["params"]), np.array(f["sigma"]), f["ellipse"]
            lines.append(
                f"{t.label}: campaign ({f['n_visits']} x {f['visit_s'] / 1e3:g} ks, "
                f"{f['n_chunks']} chunks) first-harmonic fit: c ({p[0, 0]:.3f} +- {sg[0, 0]:.3f}, "
                f"{p[0, 1]:.3f} +- {sg[0, 1]:.3f}), a ({p[1, 0]:.3f} +- {sg[1, 0]:.3f}, "
                f"{p[1, 1]:.3f} +- {sg[1, 1]:.3f}), b ({p[2, 0]:.3f} +- {sg[2, 0]:.3f}, "
                f"{p[2, 1]:.3f} +- {sg[2, 1]:.3f}) uas; chi2 {f['chi2']:.1f} / {f['dof']}")
            lines.append(
                f"{t.label}: campaign ellipse {el['major']:.3f} +- {el['sigma_major']:.3f} x "
                f"{el['minor']:.3f} +- {el['sigma_minor']:.3f} uas, PA {el['pa']:.0f} +- "
                f"{el['sigma_pa']:.0f} deg, inclination {el['inclination']:.0f} +- "
                f"{el['sigma_inclination']:.0f} deg (linearised; unreliable at low S/N)")
            # the simulation against the forecast at its own exposure: errors and pulls
            fc = harmonic_forecast(orbit, sigma1, f["visit_s"], t)["chunks"]
            want = np.array([fc["sigma_a"], fc["sigma_b"]])
            pull = (p[1:3] - np.array(f["model_params"])[1:3]) / sg[1:3]
            f["forecast_sigma_ab"], f["pull_ab"] = want.tolist(), pull.tolist()
            lines.append(
                f"{t.label}: campaign errors on a, b over the forecast at "
                f"{f['visit_s'] / 1e3:g} ks per visit: "
                + ", ".join(f"{x:.2f}" for x in (sg[1:3] / want).ravel())
                + f" (forecast sigma {want.min():.3f}-{want.max():.3f} uas); pulls of a, b "
                "from the model: " + ", ".join(f"{x:+.1f}" for x in pull.ravel())
                + f"; forecast S/N of the first harmonic {fc['snr']:.2f}")
            fo = f["fold"]
            lines.append(f"{t.label}: campaign template fold, per-chunk phases: amplitude "
                         f"{fo['amplitude']:.2f} +- {fo['error']:.2f}, chi2 {fo['chi2']:.1f} / "
                         f"{fo['dof']}")
    if scaling:
        for t in MODELS:
            s = scaling[t.name]
            js[t.name]["scaling"] = {k: v for k, v in s.items() if k != "points"}
            tn = np.array(s["t_need"])
            def at(dk, t=t, s=s, tn=tn):
                return np.interp(dk * 1e3 / t.distance_pc, s["scales"], tn) / 1e6

            def sep_at(ms, s=s, tn=tn):  # tn rises with distance: the increasing abscissa
                return float(np.interp(np.log(ms * 1e6), np.log(tn), np.array(s["sep_uas"])))

            lines.append(
                f"{t.label}: first-harmonic error per component ~ {s['k']:.0f} uas / sqrt(N_Fe) "
                f"(N_Fe detected 5.9-7 keV photons); S/N {SCALE_SNR:g} needs "
                f"N_Fe ~ {(SCALE_SNR * s['k'] / s['amp']) ** 2:.2g} at {t.distance_pc / 1e3:g} kpc "
                f"(|a, b| = {s['amp']:.3f} uas)")
            lines.append(
                f"{t.label} moved in distance (fixed luminosity): total exposure for S/N "
                f"{SCALE_SNR:g} goes as D^{s['slope']:.2f}; "
                + ", ".join(f"{at(dk):.2g} Ms at {dk} kpc" for dk in (2, 5, 10, 20)
                            if s["scales"][0] <= dk * 1e3 / t.distance_pc <= s["scales"][-1])
                + f"; 1 Ms needs a separation of {sep_at(1.0):.0f} uas, 10 Ms {sep_at(10.0):.0f} uas")
            for n, e, lab, amp, err in s["points"]:
                lines.append(f"{t.label}: simulated {lab}: {n:.3g} Fe photons, error {e:.4f} uas "
                             f"vs {s['k'] / np.sqrt(n):.4f} from the curve; template fold "
                             f"amplitude {amp:.2f} +- {err:.2f} ({amp / err:.1f} sigma)")
    if timing:
        tl, tj = timing_numbers(timing)
        lines += tl
        for k, v in tj.items():
            js[k]["timing"] = v
    (OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
    (OUT / "numbers.json").write_text(json.dumps(js, indent=1))
    print("\n".join(lines))


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stages", nargs="+",
                    default=["spectra", "orbit", "images", "sigma1", "campaign", "scaling",
                             "timing", "numbers"])
    ap.add_argument("--replot", action="store_true", help="orbit figures from the cache")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st = set(args.stages)
    su = setup()
    orbit = sigma1 = fits = scaling = timing = None

    if "spectra" in st:
        fig_spectra(su)
    if "orbit" in st:
        orbit = load_orbit() if args.replot else run_orbit()
        fig_orbit(orbit)
    if "images" in st:
        fig_images()
    if "sigma1" in st:
        sigma1 = run_sigma1(su)
    if orbit is None and (OUT / "orbit.npz").exists():
        orbit = load_orbit()
    if sigma1 is None and (OUT / "sigma1.npz").exists():
        sigma1 = load_sigma1()
    if "campaign" in st:
        if (all((DATA / f"campaign_{t.name}_chunks.npz").exists() for t in MODELS)
                and orbit is not None):
            fits = fig_campaign(orbit)
        else:
            print("campaign: skipped (run scripts/simulate_campaign.py --targets bh ns, and the "
                  "orbit stage, first)")
    if "scaling" in st:
        if orbit is not None and sigma1 is not None:
            scaling = run_scaling(orbit, sigma1)
            fig_scaling(scaling)
        else:
            print("scaling: skipped (run the orbit and sigma1 stages first)")
    if "timing" in st:
        if any((DATA / f"timing_{t.name}.npz").exists() for t in MODELS):
            timing = timing_analysis(su)
            fig_timing(timing)
        else:
            print("timing: skipped (run scripts/simulate_timing.py first)")
    if "numbers" in st:
        write_numbers(orbit, sigma1, fits, scaling, timing)


if __name__ == "__main__":
    main()
