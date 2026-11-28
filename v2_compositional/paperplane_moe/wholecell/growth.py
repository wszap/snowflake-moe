"""Single-lineage volume growth and division bookkeeping."""
from __future__ import annotations

from dataclasses import dataclass

from .state import Pool, WholeCellState


@dataclass(frozen=True)
class DivisionEvent:
    divided: bool
    time_s: float
    generation_before: int
    generation_after: int
    biomass_before_fmol: float
    biomass_after_fmol: float


class GrowthDivision:
    def __init__(self, biomass_pool: Pool, initial_biomass_fmol: float,
                 initial_volume_fL: float, division_multiple: float = 2.0,
                 compartment: str = "cytosol"):
        if initial_biomass_fmol <= 0.0 or initial_volume_fL <= 0.0:
            raise ValueError("initial biomass and volume must be > 0")
        if division_multiple <= 1.0:
            raise ValueError("division_multiple must be > 1")
        self.biomass_pool = biomass_pool
        self.birth_biomass_fmol = float(initial_biomass_fmol)
        self.birth_volume_fL = float(initial_volume_fL)
        self.division_multiple = float(division_multiple)
        self.compartment = compartment

    def update_volume(self, state: WholeCellState) -> None:
        biomass = state.amount(self.biomass_pool)
        ratio = max(biomass / self.birth_biomass_fmol, 1e-12)
        state.compartments[self.compartment].volume_fL = self.birth_volume_fL * ratio

    def maybe_divide(self, state: WholeCellState) -> DivisionEvent:
        biomass = state.amount(self.biomass_pool)
        generation_before = state.generation
        threshold = self.birth_biomass_fmol * self.division_multiple
        if biomass < threshold:
            return DivisionEvent(False, state.time_s, generation_before,
                                 generation_before, biomass, biomass)

        cell = state.compartments[self.compartment]
        for species in list(cell.amounts_fmol):
            cell.amounts_fmol[species] *= 0.5
        cell.volume_fL *= 0.5
        state.generation += 1
        # Only one daughter continues. Retain its sister for material accounting.
        from .state import CompartmentState
        sister = f"sister_{state.generation}"
        state.compartments[sister] = CompartmentState(
            sister, cell.volume_fL, dict(cell.amounts_fmol))
        self.birth_biomass_fmol = state.amount(self.biomass_pool)
        self.birth_volume_fL = cell.volume_fL
        return DivisionEvent(True, state.time_s, generation_before,
                             state.generation, biomass,
                             state.amount(self.biomass_pool))
