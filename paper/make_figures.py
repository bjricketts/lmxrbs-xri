"""Make the paper's figures (PDF) and the numbers quoted in its text, for the generic models.

Run from the repository root:

    python paper/make_figures.py                      # everything that needs no campaign
    python scripts/simulate_campaign.py --targets bh ns   # hours: the 8 x 100 ks campaigns
    python paper/make_figures.py --stages campaign numbers

Stages (default: all; ``campaign`` is skipped until data/campaign_{bh,ns}.npz exist):

* ``spectra``  Fig. spectra: the models' spectral components and the bundled ARF
* ``orbit``    renders both models at 16 phases (the slow part, ~minutes per render) and
               caches the reflection fractions, delays and Fe-band/continuum centroids in
               paper/figures/orbit.npz; Figs donor_reflection_delay and centroid_track
* ``images``   Fig. images_bh_model: the BH model at phase 0.5, its XRISALIS
               reconstructions and the model convolved with the dirty beam (memory-hungry)
* ``sigma1``   the per-photon position precision per band (Table 3), cached in sigma1.npz
* ``campaign`` Fig. campaign, from data/campaign_{bh,ns}.npz
* ``numbers``  paper/figures/numbers.txt: every number the text and tables quote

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
from lmxrbs_xri.astrometry import centroid, fold_fit  # noqa: E402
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
PHASES = np.linspace(0.0, 1.0, 17)[:-1]
PH_IMG = 0.5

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

def run_sigma1(su):
    import xrisalis as xs
    from xrisalis import recipes

    out = {}
    for t, t_exp in zip(MODELS, (600.0, 300.0)):
        m = t.scene(0.5).render()
        pt = recipes.point_source_like(m, recipes.total_spectrum(m).photon_flux())
        ph = xs.generate_photons(xs.XrimodelSource(pt), su.arf, t_exp, seed=1)
        ev = xs.redistribute(ph, su.instrument, su.rmf, seed=2)
        rows = []
        for b in BANDS + [CONT[t.name]]:
            try:
                _, _, cov, n = recipes.point_position(ev, su, energy_kev=b)
                rows.append((np.sqrt(0.5 * np.trace(cov) * n), n))
            except (ValueError, np.linalg.LinAlgError):
                rows.append((np.nan, 0))
        out[t.name] = np.array(rows)
        del ev, ph
    np.savez(OUT / "sigma1.npz", **out)
    return out


def load_sigma1():
    d = np.load(OUT / "sigma1.npz")
    return {t.name: d[t.name] for t in MODELS}


def forecast(orbit, sigma1):
    """Exposure per visit (s) for a 3 sigma detection with eight visits."""
    visits = np.geomspace(1e4, 3e6, 200)
    need = {}
    for t in MODELS:
        r = orbit[t.name][::2]
        s_fe, s_co = sigma1[t.name][BANDS.index(FE), 0], sigma1[t.name][-1, 0]
        snr = []
        for v in visits:
            covs = [np.eye(2) * (s_fe**2 / (ri[9] * v) + s_co**2 / (ri[10] * v)) for ri in r]
            snr.append(1 / fold_fit(np.zeros((len(r), 2)), covs, r[:, 7:9])[1])
        need[t.name] = float(np.interp(3.0, snr, visits))
    return need


# --------------------------------------------------------------------------- campaign

def fig_campaign(orbit):
    rng = np.random.default_rng(7)
    fits = {}
    fig, ax = plt.subplots(2, 2, figsize=(FULL, 4.2), sharex=True)
    for j, t in enumerate(MODELS):
        d = np.load(DATA / f"campaign_{t.name}.npz")
        r = d["rows"]
        ph = r[:, 0]
        cov_fe = r[:, 3:7].reshape(-1, 2, 2)
        s_co = float(np.mean(d["cont_sigma1"]))
        var_co = s_co**2 / (float(d["cont_rate"]) * float(d["visit"]))
        cont = r[:, 10:12] + rng.normal(0.0, np.sqrt(var_co), (len(r), 2))
        off = r[:, 1:3] - cont
        covs = cov_fe + np.eye(2) * var_co
        pattern = r[:, 8:10] - r[:, 10:12]
        s, ds, const, chi2, dof = fold_fit(off, covs, pattern)
        fits[t.name] = dict(amplitude=s, error=ds, chi2=chi2, dof=dof, constant=list(const))
        pf = np.linspace(0, 1, 200)
        tr = orbit[t.name]
        model = np.column_stack([np.interp(pf, np.r_[tr[:, 0], 1], np.r_[tr[:, k], tr[0, k]])
                                 for k in (7, 8)])
        for i, lab in enumerate(("East", "North")):
            a = ax[i, j]
            a.errorbar(ph, off[:, i] - const[i], np.sqrt(covs[:, i, i]), fmt="o", color="k",
                       ms=3, elinewidth=0.8, label="simulated (constant removed)")
            a.plot(pf, model[:, i], color="C1", label="model")
            a.plot(pf, s * model[:, i], color="C0", ls="--",
                   label=f"fit, amplitude {s:.2f} $\\pm$ {ds:.2f}")
            a.axhline(0, color="0.8", lw=0.6)
            a.set_ylabel(f"Fe $-$ continuum, {lab} ($\\mu$as)")
        ax[0, j].text(0.03, 0.9, t.label, transform=ax[0, j].transAxes)
        ax[1, j].set_xlabel("Orbital phase")
        ax[0, j].legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    save(fig, "campaign")
    return fits


# --------------------------------------------------------------------------- numbers

def write_numbers(orbit, sigma1, fits):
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
            d["sigma1"] = {f"{b[0]:g}-{b[1]:g}": float(v) for b, (v, _) in zip(BANDS, sg)}
            d["sigma1"]["continuum"] = float(sg[-1, 0])
            lines.append("sigma1 (uas): " + ", ".join(f"{k} {v:.0f}" for k, v in d["sigma1"].items()))
        js[t.name] = d
    if orbit is not None and sigma1 is not None:
        need = forecast(orbit, sigma1)
        for t in MODELS:
            js[t.name]["forecast_per_visit_s"] = need[t.name]
            lines.append(f"{t.label}: 3 sigma needs {need[t.name] / 1e3:.0f} ks per visit, "
                         f"{8 * need[t.name] / 1e6:.1f} Ms in all")
    if fits:
        for t in MODELS:
            f = fits[t.name]
            js[t.name]["campaign"] = {k: (float(v) if np.isscalar(v) else v) for k, v in f.items()}
            lines.append(f"{t.label}: campaign amplitude {f['amplitude']:.2f} +- {f['error']:.2f}, "
                         f"chi2 {f['chi2']:.1f} / {f['dof']}")
    (OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
    (OUT / "numbers.json").write_text(json.dumps(js, indent=1))
    print("\n".join(lines))


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stages", nargs="+",
                    default=["spectra", "orbit", "images", "sigma1", "campaign", "numbers"])
    ap.add_argument("--replot", action="store_true", help="orbit figures from the cache")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st = set(args.stages)
    su = setup()
    orbit = sigma1 = fits = None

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
        if all((DATA / f"campaign_{t.name}.npz").exists() for t in MODELS) and orbit is not None:
            fits = fig_campaign(orbit)
        else:
            print("campaign: skipped (run scripts/simulate_campaign.py --targets bh ns, and the "
                  "orbit stage, first)")
    if "numbers" in st:
        write_numbers(orbit, sigma1, fits)


if __name__ == "__main__":
    main()
