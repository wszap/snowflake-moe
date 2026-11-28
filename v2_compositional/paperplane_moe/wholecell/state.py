"""Unit-bearing state for a finite, well-mixed cell and its environment.

Units
-----
amounts: femtomole (fmol)
volume: femtolitre (fL)
concentration: millimolar (mM), using 1 mM * 1 fL = 1e-3 fmol
time: second (s)
membrane potential: millivolt (mV), inside relative to outside

``composition`` stores declared conserved moieties.  Keys may be chemical
elements (``C``, ``N``, ``P``) or explicitly coarse-grained pools
(``adenylate``, ``redox``).  An audit only proves conservation of the declared
keys; it never silently upgrades a coarse model to atomistic chemistry.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Tuple


Pool = Tuple[str, str]


def pool(compartment: str, species: str) -> Pool:
    return str(compartment), str(species)


@dataclass(frozen=True)
class Species:
    name: str
    charge: float = 0.0
    composition: Mapping[str, float] = field(default_factory=dict)
    roles: Tuple[str, ...] = ()

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.name:
            errors.append("species name is empty")
        if not math.isfinite(float(self.charge)):
            errors.append(f"{self.name}: charge must be finite")
        for key, value in self.composition.items():
            if not key or not math.isfinite(float(value)) or float(value) < 0.0:
                errors.append(f"{self.name}: invalid composition {key!r}={value!r}")
        return errors


@dataclass
class CompartmentState:
    name: str
    volume_fL: float
    amounts_fmol: Dict[str, float]

    def validate(self, species: Mapping[str, Species]) -> list[str]:
        errors: list[str] = []
        if not self.name:
            errors.append("compartment name is empty")
        if not math.isfinite(self.volume_fL) or self.volume_fL <= 0.0:
            errors.append(f"{self.name}: volume_fL must be finite and > 0")
        for name, amount in self.amounts_fmol.items():
            if name not in species:
                errors.append(f"{self.name}: unknown species {name!r}")
            if not math.isfinite(float(amount)) or float(amount) < 0.0:
                errors.append(f"{self.name}/{name}: amount must be finite and >= 0")
        return errors

    def amount(self, species: str) -> float:
        return float(self.amounts_fmol.get(species, 0.0))

    def concentration_mM(self, species: str) -> float:
        return 1000.0 * self.amount(species) / self.volume_fL

    def set_concentration_mM(self, species: str, concentration_mM: float) -> None:
        if not math.isfinite(concentration_mM) or concentration_mM < 0.0:
            raise ValueError("concentration must be finite and >= 0")
        self.amounts_fmol[species] = concentration_mM * self.volume_fL * 1e-3


@dataclass
class WholeCellState:
    species: Dict[str, Species]
    compartments: Dict[str, CompartmentState]
    temperature_K: float = 310.15
    membrane_potential_mV: float = -70.0
    time_s: float = 0.0
    generation: int = 0
    metadata: Dict[str, object] = field(default_factory=dict)

    def copy(self) -> "WholeCellState":
        return copy.deepcopy(self)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.species:
            errors.append("species registry is empty")
        if not self.compartments:
            errors.append("compartment registry is empty")
        for name, definition in self.species.items():
            if name != definition.name:
                errors.append(f"species key {name!r} differs from definition name")
            errors.extend(definition.validate())
        for name, compartment in self.compartments.items():
            if name != compartment.name:
                errors.append(f"compartment key {name!r} differs from state name")
            errors.extend(compartment.validate(self.species))
        if not math.isfinite(self.temperature_K) or self.temperature_K <= 0.0:
            errors.append("temperature_K must be finite and > 0")
        if not math.isfinite(self.membrane_potential_mV):
            errors.append("membrane_potential_mV must be finite")
        if not math.isfinite(self.time_s) or self.time_s < 0.0:
            errors.append("time_s must be finite and >= 0")
        if self.generation < 0:
            errors.append("generation must be >= 0")
        return errors

    def amount(self, key: Pool) -> float:
        compartment, species = key
        return self.compartments[compartment].amount(species)

    def concentration_mM(self, key: Pool) -> float:
        compartment, species = key
        return self.compartments[compartment].concentration_mM(species)

    def add_amount(self, key: Pool, delta_fmol: float, tolerance: float = 1e-15) -> None:
        compartment, species = key
        current = self.compartments[compartment].amount(species)
        updated = current + float(delta_fmol)
        if updated < -tolerance:
            raise ValueError(
                f"negative pool {compartment}/{species}: {current} + {delta_fmol}"
            )
        self.compartments[compartment].amounts_fmol[species] = max(0.0, updated)

    def pools(self) -> Iterable[Pool]:
        for compartment, state in self.compartments.items():
            for species in state.amounts_fmol:
                yield compartment, species

    def total_moiety(self, name: str, compartments: Iterable[str] | None = None) -> float:
        selected = set(compartments) if compartments is not None else set(self.compartments)
        return sum(
            amount * float(self.species[species].composition.get(name, 0.0))
            for compartment in selected
            for species, amount in self.compartments[compartment].amounts_fmol.items()
        )

    def total_charge_fmol_equivalent(
        self, compartments: Iterable[str] | None = None
    ) -> float:
        selected = set(compartments) if compartments is not None else set(self.compartments)
        return sum(
            amount * float(self.species[species].charge)
            for compartment in selected
            for species, amount in self.compartments[compartment].amounts_fmol.items()
        )

    def declared_moieties(self) -> Tuple[str, ...]:
        return tuple(sorted({
            name
            for definition in self.species.values()
            for name in definition.composition
        }))
