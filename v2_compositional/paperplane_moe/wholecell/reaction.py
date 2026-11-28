"""Stoichiometric reactions and explicit rate laws."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Protocol

from .state import Pool, Species, WholeCellState


class RateLaw(Protocol):
    def rate(self, state: WholeCellState, parameters: Mapping[str, float]) -> float:
        """Return reaction extent in fmol/s."""


@dataclass(frozen=True)
class MichaelisMentenLaw:
    substrate: Pool
    vmax_key: str = "vmax_fmol_s"
    km_key: str = "km_mM"

    def rate(self, state: WholeCellState, parameters: Mapping[str, float]) -> float:
        substrate = state.concentration_mM(self.substrate)
        vmax = float(parameters[self.vmax_key])
        km = float(parameters[self.km_key])
        if vmax < 0.0 or km <= 0.0:
            raise ValueError("Michaelis-Menten requires vmax >= 0 and km > 0")
        return vmax * substrate / (km + substrate)


@dataclass(frozen=True)
class MultiSubstrateSaturationLaw:
    substrates: Mapping[Pool, str]
    vmax_key: str = "vmax_fmol_s"

    def rate(self, state: WholeCellState, parameters: Mapping[str, float]) -> float:
        vmax = float(parameters[self.vmax_key])
        if vmax < 0.0:
            raise ValueError("saturation law requires vmax >= 0")
        rate = vmax
        for key, km_key in self.substrates.items():
            concentration = state.concentration_mM(key)
            km = float(parameters[km_key])
            if km <= 0.0:
                raise ValueError(f"{km_key} must be > 0")
            rate *= concentration / (km + concentration)
        return rate


@dataclass(frozen=True)
class FirstOrderAmountLaw:
    substrate: Pool
    rate_key: str = "k_per_s"

    def rate(self, state: WholeCellState, parameters: Mapping[str, float]) -> float:
        constant = float(parameters[self.rate_key])
        if constant < 0.0:
            raise ValueError("first-order rate constant must be >= 0")
        return constant * state.amount(self.substrate)


@dataclass
class Reaction:
    reaction_id: str
    stoichiometry: Dict[Pool, float]
    law: RateLaw
    parameters: Dict[str, float]
    reversible: bool = False
    notes: str = ""

    def validate(self, state: WholeCellState) -> list[str]:
        errors: list[str] = []
        if not self.reaction_id:
            errors.append("reaction_id is empty")
        if not self.stoichiometry:
            errors.append(f"{self.reaction_id}: stoichiometry is empty")
        for key, coefficient in self.stoichiometry.items():
            compartment, species = key
            if compartment not in state.compartments:
                errors.append(f"{self.reaction_id}: unknown compartment {compartment!r}")
            if species not in state.species:
                errors.append(f"{self.reaction_id}: unknown species {species!r}")
            if not math.isfinite(float(coefficient)) or coefficient == 0.0:
                errors.append(f"{self.reaction_id}/{key}: coefficient must be finite and nonzero")
        for name, value in self.parameters.items():
            if not math.isfinite(float(value)):
                errors.append(f"{self.reaction_id}: parameter {name!r} is non-finite")
        return errors

    def rate(self, state: WholeCellState) -> float:
        value = float(self.law.rate(state, self.parameters))
        if not math.isfinite(value):
            raise FloatingPointError(f"{self.reaction_id}: non-finite rate")
        if not self.reversible and value < 0.0:
            raise ValueError(f"{self.reaction_id}: irreversible reaction has negative rate")
        return value

    def balance(self, species: Mapping[str, Species]) -> dict:
        moieties = {
            name
            for definition in species.values()
            for name in definition.composition
        }
        delta = {
            name: sum(
                coefficient * float(species[pool_key[1]].composition.get(name, 0.0))
                for pool_key, coefficient in self.stoichiometry.items()
            )
            for name in sorted(moieties)
        }
        charge = sum(
            coefficient * float(species[pool_key[1]].charge)
            for pool_key, coefficient in self.stoichiometry.items()
        )
        return {"moieties": delta, "charge": charge}
