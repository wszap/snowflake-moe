"""Small-step integrator with explicit positivity protection."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .network import ReactionNetwork
from .state import WholeCellState


@dataclass(frozen=True)
class IntegrationResult:
    requested_dt_s: float
    advanced_dt_s: float
    substeps: int
    minimum_amount_fmol: float
    maximum_rate_fmol_s: float


class PositivityPreservingIntegrator:
    """Adaptive forward Euler for a reference model, not a stiff ODE solver.

    Each substep is capped so the combined derivative cannot consume more than
    ``safety`` of any finite pool.  The method is deliberately transparent and
    conservative; production-scale stiff networks should later use a validated
    BDF/SSA solver behind the same interface.
    """

    def __init__(self, max_substep_s: float = 0.1, safety: float = 0.9,
                 max_substeps: int = 1_000_000):
        if max_substep_s <= 0.0:
            raise ValueError("max_substep_s must be > 0")
        if not 0.0 < safety <= 1.0:
            raise ValueError("safety must be in (0, 1]")
        self.max_substep_s = float(max_substep_s)
        self.safety = float(safety)
        self.max_substeps = int(max_substeps)

    def advance(self, network: ReactionNetwork, state: WholeCellState,
                dt_s: float) -> IntegrationResult:
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and > 0")
        remaining = float(dt_s)
        substeps = 0
        max_rate = 0.0
        tiny = 1e-18
        while remaining > max(tiny, dt_s * 1e-14):
            if substeps >= self.max_substeps:
                raise RuntimeError("integrator exceeded max_substeps")
            rates = network.rates(state)
            derivative = network.derivative(state, rates)
            max_rate = max(max_rate, max((abs(v) for v in rates.values()), default=0.0))
            step = min(remaining, self.max_substep_s)
            for key, change_rate in derivative.items():
                if change_rate < 0.0:
                    amount = state.amount(key)
                    if amount <= tiny:
                        if change_rate < -tiny:
                            raise RuntimeError(
                                f"rate law consumes empty pool {key}: {change_rate} fmol/s"
                            )
                        continue
                    step = min(step, self.safety * amount / (-change_rate))
            if step <= tiny:
                raise RuntimeError("integrator step collapsed; check rate laws and pool scales")
            for key, change_rate in derivative.items():
                state.add_amount(key, change_rate * step)
            state.time_s += step
            remaining -= step
            substeps += 1

        minimum = min((state.amount(key) for key in state.pools()), default=0.0)
        return IntegrationResult(
            requested_dt_s=float(dt_s),
            advanced_dt_s=float(dt_s - max(remaining, 0.0)),
            substeps=substeps,
            minimum_amount_fmol=minimum,
            maximum_rate_fmol_s=max_rate,
        )
