"""Schematic of an xrimodel scene and its ray marching (paper, Section 2), as PDF.

A cut through an X-ray binary in the plane that contains the line of sight: a lamp (the
corona), a Roche-lobe body (the donor), a flared-disc body and an optically thin volume,
with rays towards the observer, their three sets of samples (even, clustered in the
volume, equi-angular about the lamp), and a sample's path to the lamp with its scattering
angle. Not to
scale. Needs only numpy and matplotlib:

    python paper/make_schematic.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Ellipse, Polygon  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "mathtext.fontset": "stix",
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

Q = 0.6 / 1.7  # donor / compact-object mass ratio (NS model)
INC = np.radians(55.0)  # line of sight, from the orbital axis (drawn, not to scale)


def roche_potential(x, z, q=Q):
    """Roche potential in the x-z plane (compact object at 0, donor at 1, units of a)."""
    r1 = np.hypot(x, z)
    r2 = np.hypot(x - 1.0, z)
    return -1.0 / r1 - q / r2 - 0.5 * (1 + q) * (x - q / (1 + q)) ** 2


def l1_point(q=Q):
    xs = np.linspace(0.2, 0.9, 20001)
    phi = roche_potential(xs, np.zeros_like(xs), q)
    return xs[np.argmax(phi)]


def main():
    fig, ax = plt.subplots(figsize=(3.35, 2.75))
    ax.set_aspect("equal")
    ax.axis("off")

    # donor: just inside its Roche lobe
    xg, zg = np.meshgrid(np.linspace(0.3, 1.8, 700), np.linspace(-0.7, 0.7, 700))
    phi = roche_potential(xg, zg)
    xl1 = l1_point()
    level = roche_potential(np.array([xl1 + 0.015]), np.array([0.0]))[0]
    inside = (phi < level) & (xg > xl1)
    ax.contourf(xg, zg, np.where(inside, 1.0, 0.0), levels=[0.5, 1.5], colors=["#f2c48d"])
    ax.contour(xg, zg, np.where(inside, 1.0, 0.0), levels=[0.5], colors=["#b5762a"],
               linewidths=0.8)
    ax.text(1.12, -0.1, "body:\nRoche-lobe\ndonor", ha="center", va="center", fontsize=6.5)

    # optically thin volume (e.g. an accretion-disc corona or a wind)
    ax.add_patch(Ellipse((0.0, 0.0), 0.78, 0.5, facecolor="#cfe3f7", edgecolor="#5b8fc9",
                         ls="--", lw=0.7, zorder=0))
    ax.text(-0.67, 0.08, "volume:\noptically\nthin gas", ha="center", va="center",
            fontsize=6.5, color="#2f5f99")

    # flared disc (thickness exaggerated)
    r = np.linspace(0.02, 0.33, 50)
    h = 0.012 + 0.13 * (r / 0.33) ** 1.6
    disc = np.r_[np.c_[r, h], np.c_[r[::-1], -h[::-1]], np.c_[-r, -h], np.c_[-r[::-1], h[::-1]]]
    ax.add_patch(Polygon(disc, closed=True, facecolor="#9d9d9d", edgecolor="#555555",
                         lw=0.6, zorder=2))
    ax.annotate("body: flared disc", (-0.3, -0.1), (-0.95, -0.45), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))

    # lamp
    ax.plot(0, 0, marker="*", ms=9, color="#d62728", zorder=5, mec="k", mew=0.3)
    ax.annotate("lamp (corona)", (0.0, -0.01), (-0.1, -0.58), fontsize=6.5,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))

    # rays towards the observer: direction n, offsets b across the sky
    n = np.array([-np.sin(INC), np.cos(INC)])
    perp = np.array([n[1], -n[0]])
    s_max, s_back = 0.85, 0.9
    hit = None
    for k, b in enumerate((-0.24, -0.05, 0.14, 0.33, 0.52)):
        p0 = np.array([0.55, 0.0]) + b * perp
        s = np.linspace(-s_back, s_max, 400)
        pts = p0[None, :] + s[:, None] * n[None, :]
        # front-most hit on the donor (from the observer's side)
        ph = roche_potential(pts[:, 0], pts[:, 1])
        in_donor = (ph < level) & (pts[:, 0] > xl1)
        s_front = s[in_donor].max() if in_donor.any() else -np.inf
        vis = s >= s_front
        ax.plot(pts[vis, 0], pts[vis, 1], color="0.25", lw=0.6, zorder=3)
        ax.plot(pts[~vis, 0], pts[~vis, 1], color="0.6", lw=0.5, ls=":", zorder=3)
        end = pts[-1]
        ax.annotate("", end + 0.12 * n, end, arrowprops=dict(arrowstyle="-|>", lw=0.6,
                                                             color="0.25"))
        if k == 3:  # the ray we annotate: samples and its hit on the donor
            sc = np.linspace(-s_back, s_max, 13)
            sc = sc[sc > s_front]
            pc = p0 + sc[:, None] * n
            ax.plot(pc[:, 0], pc[:, 1], "o", ms=2.2, color="0.25", zorder=4)
            hit = p0 + s_front * n
            ax.plot(*hit, "s", ms=3.2, color="#b5762a", mec="k", mew=0.4, zorder=6)
        if k == 1:  # a ray through the gas: fine samples clustered in the volume
            t = (np.arange(1, 9) / 8) ** 2
            centre_s = -p0 @ n
            sf = np.r_[centre_s - 0.3 * t, centre_s + 0.3 * t]
            pf = p0 + sf[:, None] * n
            ell = (pf[:, 0] / 0.39) ** 2 + (pf[:, 1] / 0.25) ** 2 < 1
            pf = pf[ell]
            ax.plot(pf[:, 0], pf[:, 1], "o", ms=1.8, color="#2f5f99", zorder=4)
            samp = pf[np.argmax(pf[:, 1])]
            ax.plot([samp[0], 0.0], [samp[1], 0.0], color="#d62728", lw=0.6, ls="--",
                    zorder=4)
            ax.text(0.5 * samp[0] + 0.02, 0.5 * samp[1] + 0.035, r"$d$", color="#d62728",
                    fontsize=7)
            # scattering angle theta between the lamp's light and the line of sight
            u = samp / np.hypot(*samp)
            a0, a1 = np.degrees(np.arctan2(u[1], u[0])), np.degrees(np.arctan2(n[1], n[0]))
            ax.add_patch(Arc(samp, 0.16, 0.16, theta1=min(a0, a1), theta2=max(a0, a1),
                             color="#d62728", lw=0.6, zorder=5))
            mid = np.radians(0.5 * (a0 + a1))
            ax.text(samp[0] + 0.11 * np.cos(mid), samp[1] + 0.11 * np.sin(mid), r"$\theta$",
                    color="#d62728", fontsize=7, ha="center", va="center")
        if k in (0, 1, 2):  # equi-angular samples about the lamp (Kulla & Fajardo 2012)
            s0 = -p0 @ n  # closest approach to the lamp at the origin
            dist = np.hypot(*(p0 + s0 * n))
            lo, hi = np.arctan((-s_back - s0) / dist), np.arctan((s_max - s0) / dist)
            sa = s0 + dist * np.tan(np.linspace(lo, hi, 11)[1:-1])
            sa = sa[sa > s_front]  # only in front of the first body crossed
            pa = p0 + sa[:, None] * n
            ax.plot(pa[:, 0], pa[:, 1], "o", ms=1.6, color="#ff7f0e", zorder=4)

    # the hit point: incident and emitted directions
    if hit is not None:
        ax.plot([hit[0], 0.0], [hit[1], 0.0], color="#d62728", lw=0.6, ls="--", zorder=4)
        ax.text(hit[0] + 0.02, hit[1] - 0.04, r"$\mu_\mathrm{i},\,\mu_\mathrm{e}$",
                fontsize=6.5, ha="left", va="top")

    # labels
    top = np.array([0.55, 0.0]) + 0.52 * perp + (s_max + 0.14) * n
    ax.text(top[0] - 0.02, top[1] + 0.03, r"to observer, $\hat{\boldsymbol{n}}$", fontsize=6.5)
    ax.set_xlim(-0.98, 1.5)
    ax.set_ylim(-0.66, 1.0)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "schematic.pdf")
    print(f"wrote {OUT / 'schematic.pdf'}")


if __name__ == "__main__":
    main()
