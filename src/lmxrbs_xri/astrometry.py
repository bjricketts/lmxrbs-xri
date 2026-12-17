"""Spectro-astrometry: where in the sky the Fe-band light sits relative to the continuum.

The donor's reflection is a larger share of the light in the Fe band than in the
continuum, so the Fe-band centroid sits slightly towards the donor and follows it around
the orbit. These functions give the model's centroids (truth), simulate the centroid an
observation measures from its photons' fringe phases (``xrisalis.evaluate.position_sums``),
and fit the measured offsets around the orbit: either with the model's orbital pattern
plus a constant (instrumental) offset (``fold_fit``), or with a constant plus harmonics of
the orbital phase, each measurement at its own phase (``harmonic_fit``).
"""

from __future__ import annotations

import copy

import numpy as np
import xrimodel as xm
from xrisalis import evaluate as xe
from xrisalis import generate_photons, redistribute
from xrisalis import recipes as xr
from xrisalis.sources import XrimodelSource


def centroid(model, band, setup=None):
    """The model's detected-count-weighted centroid in the (true-energy) ``band``, keV:
    (East, North) uas, and the count rate (counts/s, ARF summed over baselines)."""
    sx = sy = sr = 0.0
    for layer in model.layers:
        x, y, r = xr.pixel_rates(layer, *band, nbin=12, setup=setup)
        sx, sy, sr = sx + np.sum(r * x), sy + np.sum(r * y), sr + r.sum()
    return sx / sr, sy / sr, sr


def band_limited(model, lo, hi):
    """A copy of ``model`` that emits only photons with rest-frame energies in [lo, hi] keV
    (each layer's spectrum cut there and its flux reduced to the part inside), so a
    simulation of one band does not draw the photons it would discard. Keep a margin of a
    few detector resolutions around the detected band you select."""
    out = copy.deepcopy(model)
    for layer in out.layers:
        if hasattr(layer, "maps"):
            frac = []
            for k, t in enumerate(layer.templates):
                f = np.diff(t.cdf_at(np.array([lo, hi])))[0]
                keep = (t.edges[1:] > lo) & (t.edges[:-1] < hi)
                v = np.where(keep, t.values, 0.0)
                layer.templates[k] = xm.Spectrum(t.edges, v / max(f, 1e-300), t.name)
                frac.append(f)
            layer.maps["NORM"] = layer.maps["NORM"] * np.asarray(frac)[layer.maps["TIDX"].astype(int)]
        else:
            sp = layer.spectrum
            keep = (sp.edges[1:] > lo) & (sp.edges[:-1] < hi)
            layer.spectrum = xm.Spectrum(sp.edges, np.where(keep, sp.values, 0.0), sp.name)
    return out


def measure(model, exposure, band, true_band, setup=None, chunk=2e4, seed=0):
    """Simulate ``exposure`` s of ``model`` through XRISALIS and measure the centroid of the
    photons with detected energies in ``band`` (keV) from their fringe phases, about the
    model's reference position (the compact object). Only photons with true energies in
    ``true_band`` are drawn; the exposure is simulated in chunks of ``chunk`` s whose
    position sums are added. Returns (east, north, cov, n) as
    ``xrisalis.evaluate.position_from_sums``."""
    setup = xr.bundled() if setup is None else setup
    m = band_limited(model, *true_band)
    total = None
    t_done, k = 0.0, 0
    while t_done < exposure - 1e-6:
        dt = min(chunk, exposure - t_done)
        ph = generate_photons(XrimodelSource(m), setup.arf, dt, seed=seed + 2 * k)
        ev = redistribute(ph, setup.instrument, setup.rmf, seed=seed + 2 * k + 1)
        s = xe.position_sums(*xr.visibilities(ev, setup, energy_kev=band,
                                              phase_center=(model.ra, model.dec)))
        total = s if total is None else xe.add_sums(total, s)
        t_done += dt
        k += 1
    return xe.position_from_sums(total)


def fold_fit(offsets, covs, pattern):
    """Fit measured centroid offsets around the orbit, ``offsets`` (n, 2) uas with 2x2
    covariances ``covs``, as a constant offset plus ``s`` times the model's orbital
    ``pattern`` (n, 2): weighted least squares. Returns (s, sigma_s, constant (2,),
    chi2, dof)."""
    a_rows, y, w = [], [], []
    for d, c, p in zip(np.asarray(offsets), np.asarray(covs), np.asarray(pattern)):
        a_rows.append(np.column_stack([np.eye(2), p]))
        y.append(d)
        w.append(np.linalg.inv(c))
    fisher = sum(a.T @ wi @ a for a, wi in zip(a_rows, w))
    rhs = sum(a.T @ wi @ yi for a, wi, yi in zip(a_rows, w, y))
    cov = np.linalg.inv(fisher)
    p = cov @ rhs
    chi2 = float(sum((yi - a @ p) @ wi @ (yi - a @ p) for a, wi, yi in zip(a_rows, w, y)))
    return float(p[2]), float(np.sqrt(cov[2, 2])), p[:2], chi2, 2 * len(y) - 3


def fold_sigma(pattern, rates, exposure_per_phase, sigma1):
    """Expected sigma of ``s`` (the pattern's amplitude, 1 for the model) for a fold fit
    with a free constant, from photon noise alone: ``rates`` counts/s in the band per
    phase, ``sigma1`` the one-axis per-photon precision (uas)."""
    covs = [np.eye(2) * sigma1**2 / (r * exposure_per_phase) for r in rates]
    return fold_fit(np.zeros_like(np.asarray(pattern)), covs, pattern)[1]


# --------------------------------------------------------------------------- harmonic fit
#
# For a circular orbit every point that co-rotates with the binary moves on the sky as a pure
# first harmonic in orbital phase, Delta(phi) = c + a cos 2 pi phi + b sin 2 pi phi, with a
# and b two-vectors: the Thiele-Innes linearisation of an astrometric orbit (Wright & Howard
# 2009) for e = 0. A flux-weighted centroid is not such a point: the reflection's brightness
# changes with phase, and occultation and the angle dependence of reflection add higher
# harmonics. The fit is linear in c, a_n, b_n, so it needs no model template, and each
# measurement enters at its own phase (no binning in phase).


def _harmonic_design(phases, n_harm):
    """Basis (n, 2 n_harm + 1): 1, cos 2 pi phi, sin 2 pi phi, cos 4 pi phi, ..."""
    ph = 2 * np.pi * np.asarray(phases, float)[:, None] * np.arange(1, n_harm + 1)
    basis = np.empty((len(ph), 2 * n_harm + 1))
    basis[:, 0] = 1.0
    basis[:, 1::2], basis[:, 2::2] = np.cos(ph), np.sin(ph)
    return basis


def harmonic_fisher(phases, covs, n_harm=1):
    """Fisher matrix of the harmonic model's parameters (see ``harmonic_fit``) for offsets
    at ``phases`` with 2x2 covariances ``covs``."""
    basis = _harmonic_design(phases, n_harm)
    w = np.linalg.inv(np.asarray(covs, float))
    # F[(j, p), (k, q)] = sum_i basis_ij basis_ik W_i[p, q]
    f = np.einsum("ij,ik,ipq->jpkq", basis, basis, w)
    m = 2 * (2 * n_harm + 1)
    return f.reshape(m, m)


def harmonic_fit(phases, offsets, covs, n_harm=1):
    """Fit centroid offsets ``offsets`` (n, 2) uas, measured at orbital ``phases`` (n,) with
    2x2 covariances ``covs`` (n, 2, 2), as

        Delta(phi) = c + sum_{k=1}^{n_harm} [a_k cos 2 pi k phi + b_k sin 2 pi k phi]

    by weighted least squares. Each measurement keeps its own phase, so short chunks of a
    long visit are not smeared together.

    Returns (params, cov, chi2, dof): ``params`` (2 n_harm + 1, 2), rows c, a_1, b_1, a_2,
    b_2, ..., columns (East, North); ``cov`` the covariance of ``params.ravel()``, i.e.
    ordered c_E, c_N, a1_E, a1_N, b1_E, b1_N, ...; dof = 2 n - 2 (2 n_harm + 1)."""
    offsets = np.asarray(offsets, float)
    covs = np.asarray(covs, float)
    basis = _harmonic_design(phases, n_harm)
    w = np.linalg.inv(covs)
    fisher = harmonic_fisher(phases, covs, n_harm)
    rhs = np.einsum("ij,ipq,iq->jp", basis, w, offsets).ravel()
    cov = np.linalg.inv(fisher)
    params = (cov @ rhs).reshape(-1, 2)
    res = offsets - basis @ params
    chi2 = float(np.einsum("ip,ipq,iq->", res, w, res))
    return params, cov, chi2, 2 * len(offsets) - params.size


def harmonic_track(params, phases):
    """The harmonic model of ``harmonic_fit`` evaluated at ``phases``: (n, 2) uas."""
    params = np.asarray(params, float)
    return _harmonic_design(phases, (len(params) - 1) // 2) @ params


def model_harmonics(phases, track, n_harm=1):
    """The model's own c, a_k, b_k (same layout as ``harmonic_fit``'s params) from its
    centroid ``track`` (n, 2) at ``phases``, e.g. the dE, dN columns of
    paper/figures/orbit.npz, or centroids of ``scene(phase).render()`` at phases you choose.
    An unweighted least-squares fit: for n equally spaced phases and n_harm < n / 2 these
    are the discrete Fourier coefficients."""
    track = np.asarray(track, float)
    return harmonic_fit(phases, track, np.broadcast_to(np.eye(2), (len(track), 2, 2)),
                        n_harm)[0]


def harmonic_ellipse(a, b, cov=None):
    """The ellipse traced by the first harmonic, a cos 2 pi phi + b sin 2 pi phi, with
    ``a`` and ``b`` (East, North) uas, and ``cov`` the 4x4 covariance of (a_E, a_N, b_E,
    b_N) if errors are wanted (linear propagation; unreliable when the semi-axes are not
    several times their errors, or near a circle, where the position angle is undefined).

    Returns a dict: ``major``, ``minor`` (semi-axes, uas), ``pa`` (position angle of the
    major axis, degrees East of North, in [0, 180)), ``sense`` (+1 if the track runs
    counterclockwise as seen on the sky, with East to the left, i.e. from North towards
    East; -1 if clockwise; this is -sign det[a b] with rows East, North) and
    ``inclination`` (degrees, arccos(minor / major), in [0, 90]); with ``cov``, also
    ``sigma_major``, ``sigma_minor``, ``sigma_pa``, ``sigma_inclination``.

    Ambiguities. The axis ratio fixes only |cos i|. The sense of motion separates i from
    180 - i, given a convention for which way the orbit turns. The position angle of the line of nodes is known only modulo 180 deg: which node is
    ascending needs radial-velocity-like information, which here the echo delay can give
    (longest at the donor's superior conjunction). Above all, arccos(minor / major) is the
    inclination only for a point that co-rotates with constant weight. A flux-weighted
    centroid whose weight changes with phase (the donor's reflection brightens towards
    superior conjunction; occultation) has its first harmonic distorted and gains higher
    harmonics. Compare with the model's own harmonics (``model_harmonics``) before reading
    an inclination off a measured ellipse."""

    def shape(v):
        m = np.array([[v[0], v[2]], [v[1], v[3]]])  # columns a, b; rows East, North
        u, s, _ = np.linalg.svd(m)
        pa = np.degrees(np.arctan2(u[0, 0], u[1, 0])) % 180.0
        inc = np.degrees(np.arccos(np.clip(s[1] / s[0], 0.0, 1.0)))
        return np.array([s[0], s[1], pa, inc]), -int(np.sign(np.linalg.det(m)))

    v = np.r_[np.asarray(a, float), np.asarray(b, float)]
    (major, minor, pa, inc), sense = shape(v)
    out = dict(major=float(major), minor=float(minor), pa=float(pa), sense=sense,
               inclination=float(inc))
    if cov is not None:
        eps = 1e-6 * max(major, 1e-30)
        jac = np.empty((4, 4))
        for k in range(4):
            dv = np.zeros(4)
            dv[k] = eps
            d = shape(v + dv)[0] - shape(v - dv)[0]
            d[2] = (d[2] + 90.0) % 180.0 - 90.0  # PA wraps at 180 deg
            jac[:, k] = d / (2 * eps)
        err = np.sqrt(np.diag(jac @ np.asarray(cov, float) @ jac.T))
        out.update(sigma_major=float(err[0]), sigma_minor=float(err[1]),
                   sigma_pa=float(err[2]), sigma_inclination=float(err[3]))
    return out


def harmonic_sigma(phases, rates, exposures, sigma1, n_harm=1):
    """Expected errors on the harmonic fit's parameters from photon noise alone, for
    measurements at orbital ``phases`` (n,) of ``exposures`` s each (scalar or (n,)): the
    counterpart of ``fold_sigma`` for ``harmonic_fit``.

    ``rates`` are the counts/s in the band at each phase, (n,), or (n, n_bands) with
    ``sigma1`` (n_bands,) one-axis per-photon precisions (uas), for an offset between bands
    (e.g. Fe band and continuum, whose variances add). Returns ``(sigma, fisher)``:
    ``sigma`` (2 n_harm + 1, 2) laid out as ``harmonic_fit``'s params, and the Fisher
    matrix, for signal-to-noise ratios such as sqrt(theta^T F theta) of a model's harmonics
    theta."""
    rates = np.asarray(rates, float)
    rates = rates[:, None] if rates.ndim == 1 else rates
    s1 = np.broadcast_to(np.atleast_1d(np.asarray(sigma1, float)), rates.shape[1:])
    t = np.broadcast_to(np.asarray(exposures, float), rates.shape[:1])
    var = np.sum(s1**2 / (rates * t[:, None]), axis=1)
    fisher = harmonic_fisher(phases, var[:, None, None] * np.eye(2), n_harm)
    return np.sqrt(np.diag(np.linalg.inv(fisher))).reshape(-1, 2), fisher


def harmonic_snr(theta, fisher, n_harm_signal=1):
    """Signal-to-noise ratio of the harmonics ``theta`` (``harmonic_fit`` layout, from
    ``model_harmonics``) given a ``fisher`` matrix, after marginalising over the constant
    (and over any harmonics above ``n_harm_signal`` that ``fisher`` includes): sqrt of the
    expected Delta chi^2 between the true track and a constant offset."""
    theta = np.asarray(theta, float).ravel()
    k = 2 * (2 * n_harm_signal + 1)
    cov = np.linalg.inv(fisher)[2:k, 2:k]
    sig = theta[2:k]
    return float(np.sqrt(sig @ np.linalg.solve(cov, sig)))


__all__ = ["band_limited", "centroid", "fold_fit", "fold_sigma", "harmonic_ellipse",
           "harmonic_fisher", "harmonic_fit", "harmonic_sigma", "harmonic_snr",
           "harmonic_track", "measure", "model_harmonics"]
