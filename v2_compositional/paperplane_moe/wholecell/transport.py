"""Passive and ATP-coupled membrane transport."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from .reaction import Reaction
from .state import Pool, WholeCellState, pool


GAS_CONSTANT_J_MOL_K = 8.314462618
FARADAY_C_MOL = 96485.33212


@dataclass(frozen=True)
class PassiveElectrochemicalLaw:
    outside: Pool
    inside: Pool
    charge: float
    permeability_fL_s: float

    def rate(self, state: WholeCellState, parameters: Mapping[str, float]) -> float:
        permeability = float(parameters.get("permeability_fL_s", self.permeability_fL_s))
        if permeability < 0.0:
            raise ValueError("permeability must be >= 0")
        outside = state.concentration_mM(self.outside)
        inside = state.concentration_mM(self.inside)
        voltage_V = state.membrane_potential_mV * 1e-3
        exponent = self.charge * FARADAY_C_MOL * voltage_V / (
            GAS_CONSTANT_J_MOL_K * state.temperature_K
        )
        exponent = max(-50.0, min(50.0, exponent))
        inward_drive_mM = outside - inside * math.exp(exponent)
        # mM * fL = 1e-3 fmol
        return permeability * inward_drive_mM * 1e-3


@dataclass(frozen=True)
class ActiveCarrierLaw:
    outside: Pool
    atp: Pool

    def rate(self, state: WholeCellState, parameters: Mapping[str, float]) -> float:
        substrate = state.concentration_mM(self.outside)
        atp = state.concentration_mM(self.atp)
        vmax = float(parameters["vmax_fmol_s"])
        km = float(parameters["km_mM"])
        atp_km = float(parameters["atp_km_mM"])
        if min(vmax, km, atp_km) < 0.0 or km == 0.0 or atp_km == 0.0:
            raise ValueError("active transport parameters must be positive")
        return vmax * substrate / (km + substrate) * atp / (atp_km + atp)


def passive_transport(
    reaction_id: str,
    species: str,
    *,
    outside: str = "medium",
    inside: str = "cytosol",
    charge: float = 0.0,
    permeability_fL_s: float = 1.0,
) -> Reaction:
    outside_pool, inside_pool = pool(outside, species), pool(inside, species)
    return Reaction(
        reaction_id,
        {outside_pool: -1.0, inside_pool: 1.0},
        PassiveElectrochemicalLaw(outside_pool, inside_pool, charge, permeability_fL_s),
        {"permeability_fL_s": permeability_fL_s},
        reversible=True,
        notes="finite-pool electrodiffusive transport",
    )


def atp_coupled_import(
    reaction_id: str,
    species: str,
    *,
    outside: str = "medium",
    inside: str = "cytosol",
    atp_cost: float = 1.0,
    vmax_fmol_s: float = 1e-5,
    km_mM: float = 0.5,
    atp_km_mM: float = 0.2,
) -> Reaction:
    outside_pool = pool(outside, species)
    atp_pool = pool(inside, "ATP")
    return Reaction(
        reaction_id,
        {
            outside_pool: -1.0,
            pool(inside, species): 1.0,
            atp_pool: -float(atp_cost),
            pool(inside, "ADP"): float(atp_cost),
            pool(inside, "Pi"): float(atp_cost),
        },
        ActiveCarrierLaw(outside_pool, atp_pool),
        {
            "vmax_fmol_s": vmax_fmol_s,
            "km_mM": km_mM,
            "atp_km_mM": atp_km_mM,
        },
        notes="carrier import explicitly coupled to ATP hydrolysis",
    )
