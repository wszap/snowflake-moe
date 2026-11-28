"""Energy/redox diagnostics and balanced coarse-grained reactions."""
from __future__ import annotations

from .reaction import FirstOrderAmountLaw, MultiSubstrateSaturationLaw, Reaction
from .state import WholeCellState, pool


def adenylate_energy_charge(state: WholeCellState, compartment: str = "cytosol") -> float | None:
    atp = state.amount(pool(compartment, "ATP"))
    adp = state.amount(pool(compartment, "ADP"))
    amp = state.amount(pool(compartment, "AMP"))
    total = atp + adp + amp
    return (atp + 0.5 * adp) / total if total > 0.0 else None


def redox_ratio(state: WholeCellState, compartment: str = "cytosol") -> float | None:
    nadh = state.amount(pool(compartment, "NADH"))
    nad = state.amount(pool(compartment, "NAD"))
    return nadh / nad if nad > 0.0 else None


def atp_maintenance(k_per_s: float = 1e-3, compartment: str = "cytosol") -> Reaction:
    atp = pool(compartment, "ATP")
    return Reaction(
        "atp_maintenance",
        {atp: -1.0, pool(compartment, "ADP"): 1.0,
         pool(compartment, "Pi"): 1.0},
        FirstOrderAmountLaw(atp),
        {"k_per_s": k_per_s},
        notes="non-growth ATP maintenance",
    )


def oxidative_phosphorylation(vmax_fmol_s: float = 2e-5) -> Reaction:
    return Reaction(
        "oxidative_phosphorylation",
        {
            pool("cytosol", "NADH"): -1.0,
            pool("cytosol", "O2"): -0.5,
            pool("cytosol", "ADP"): -1.0,
            pool("cytosol", "Pi"): -1.0,
            pool("cytosol", "NAD"): 1.0,
            pool("cytosol", "ATP"): 1.0,
        },
        MultiSubstrateSaturationLaw({
            pool("cytosol", "NADH"): "km_nadh_mM",
            pool("cytosol", "O2"): "km_o2_mM",
            pool("cytosol", "ADP"): "km_adp_mM",
            pool("cytosol", "Pi"): "km_pi_mM",
        }),
        {
            "vmax_fmol_s": vmax_fmol_s,
            "km_nadh_mM": 0.05,
            "km_o2_mM": 0.01,
            "km_adp_mM": 0.1,
            "km_pi_mM": 0.1,
        },
        notes="coarse-grained respiratory ATP production; proton gradient not yet explicit",
    )
