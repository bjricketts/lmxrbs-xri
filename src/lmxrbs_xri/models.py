"""The paper's two generic systems: a black hole and a neutron star low-mass X-ray binary.

These are not fits to individual sources. Their parameters are typical of observed systems
and rounded (paper, Section 4); the published values they were rounded from are in
:mod:`lmxrbs_xri.targets`, whose ``Target`` machinery they reuse. Sky positions are
arbitrary.

* ``BH_MODEL`` ("bh"): a long-period black hole LMXB with a giant donor in a bright, soft
  state behind a large Galactic column.
* ``NS_MODEL`` ("ns"): a bright Z source on its horizontal branch.
"""

from __future__ import annotations

from .targets import CYGX2, GRS1915, Variability, _line, _scaled

BH_MODEL = GRS1915.with_(
    name="bh", label="BH model",
    ra=270.0, dec=0.0,  # arbitrary
    distance_pc=9000.0,
    m_compact=11.0,
    m_donor=0.5,
    period_days=34.0,
    inclination=65.0,
    node_pa=50.0,  # arbitrary
    nh_ism=4e22,
    corona=_scaled({"kind": "powerlaw", "gamma": 2.4}, 1e-8, lo=2.0, hi=10.0),
    disc={"kind": "sum", "parts": [{"kind": "diskbb", "t_in": 1.8, "norm": 80.0},
                                   {"kind": "gaussian_line", "e0": 6.6, "sigma": 0.6,
                                    "flux": 0.012}]},
    variability={
        "broadband": Variability(lorentzians=((0.15, 0.05, 0.0), (0.10, 2.0, 0.0)),
                                 note="two zero-centred Lorentzians, 18% rms in total"),
    },
    r_disc_out_rg=2.0e6,
    refs={"note": "generic: rounded, representative parameters (paper, Section 4)"},
)

NS_MODEL = CYGX2.with_(
    name="ns", label="NS model",
    ra=90.0, dec=0.0,  # arbitrary
    distance_pc=7000.0,
    m_compact=1.7,
    m_donor=0.6,
    period_days=10.0,
    inclination=60.0,
    node_pa=0.0,  # arbitrary
    nh_ism=2e21,
    corona=_scaled({"kind": "xspec", "model": "C_compTT", "params": [0.0, 0.9, 3.0, 4.0, 1.0]},
                   2e-8),
    disc={"kind": "sum", "parts": [_scaled({"kind": "diskbb", "t_in": 0.6}, 8e-9),
                                   _line(6.4, 1.0, 0.3e-9)]},
    variability={
        "high": Variability(powerlaws=((0.045, 1.6, 1e-3, 1.0),), f_min=1e-3,
                            note="brighter state: strong, steep VLFN, no NBO"),
        "medium": Variability(powerlaws=((0.01, 1.0, 1e-3, 1.0),),
                              lorentzians=((0.015, 1.5, 5.5),), f_min=1e-3,
                              note="fainter state: weak, flat VLFN and a 5.5 Hz NBO"),
    },
    r_disc_out_rg=2.5e6,
    refs={"note": "generic: rounded, representative parameters (paper, Section 4)"},
)

MODELS = {m.name: m for m in (BH_MODEL, NS_MODEL)}

__all__ = ["BH_MODEL", "MODELS", "NS_MODEL"]
