"""Reaction network over finite intracellular and extracellular pools."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Iterable, Mapping

from .reaction import Reaction
from .state import Pool, WholeCellState


@dataclass
class ReactionNetwork:
    reactions: list[Reaction]
    balance_tolerance: float = 1e-10
    _by_id: Dict[str, Reaction] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._by_id = {reaction.reaction_id: reaction for reaction in self.reactions}
        if len(self._by_id) != len(self.reactions):
            raise ValueError("reaction ids must be unique")

    def reaction(self, reaction_id: str) -> Reaction:
        return self._by_id[reaction_id]

    def validate(self, state: WholeCellState, require_balanced: bool = True) -> list[str]:
        errors = state.validate()
        for reaction in self.reactions:
            invalid = reaction.validate(state)
            errors.extend(invalid)
            if require_balanced and not invalid:
                balance = reaction.balance(state.species)
                for name, delta in balance["moieties"].items():
                    if abs(float(delta)) > self.balance_tolerance:
                        errors.append(
                            f"{reaction.reaction_id}: declared moiety {name} is unbalanced ({delta:+g})"
                        )
                if abs(float(balance["charge"])) > self.balance_tolerance:
                    errors.append(
                        f"{reaction.reaction_id}: charge is unbalanced "
                        f"({float(balance['charge']):+g})"
                    )
        return errors

    def rates(self, state: WholeCellState) -> Dict[str, float]:
        return {reaction.reaction_id: reaction.rate(state) for reaction in self.reactions}

    def derivative(
        self, state: WholeCellState, rates: Mapping[str, float] | None = None
    ) -> Dict[Pool, float]:
        active_rates = dict(rates) if rates is not None else self.rates(state)
        derivative: Dict[Pool, float] = {key: 0.0 for key in state.pools()}
        for reaction in self.reactions:
            extent_rate = float(active_rates[reaction.reaction_id])
            for key, coefficient in reaction.stoichiometry.items():
                derivative[key] = derivative.get(key, 0.0) + coefficient * extent_rate
        return derivative

    def parameter_vector(self, names: Iterable[str]) -> list[float]:
        values = []
        for qualified in names:
            reaction_id, parameter = qualified.split(".", 1)
            values.append(float(self.reaction(reaction_id).parameters[parameter]))
        return values

    def set_parameter_vector(self, names: Iterable[str], values: Iterable[float]) -> None:
        updates = []
        for qualified, value in zip(names, values, strict=True):
            reaction_id, parameter = qualified.split(".", 1)
            target = self.reaction(reaction_id).parameters
            if parameter not in target:
                raise KeyError(qualified)
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"kinetic parameter {qualified!r} must be > 0")
            updates.append((target, parameter, float(value)))
        for target, parameter, value in updates:
            target[parameter] = value
