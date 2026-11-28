"""Mechanistic minimal-cell foundation with a compositional kinetics adapter.

This package is intentionally separate from the language-model forward path.
It models finite chemical pools first; neural experts may only propose kinetic
parameters which are checked by the same mechanistic simulator.
"""

from .state import CompartmentState, Species, WholeCellState, pool
from .reaction import (
    FirstOrderAmountLaw,
    MichaelisMentenLaw,
    MultiSubstrateSaturationLaw,
    Reaction,
)
from .network import ReactionNetwork
from .integrator import IntegrationResult, PositivityPreservingIntegrator
from .growth import DivisionEvent, GrowthDivision
from .validation import audit_wholecell

__all__ = [
    "Species", "CompartmentState", "WholeCellState", "pool",
    "Reaction", "MichaelisMentenLaw", "MultiSubstrateSaturationLaw",
    "FirstOrderAmountLaw", "ReactionNetwork",
    "IntegrationResult", "PositivityPreservingIntegrator",
    "DivisionEvent", "GrowthDivision", "audit_wholecell",
]
