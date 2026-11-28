"""True parameter composition for whole-cell kinetic adaptation."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComposedKineticParameters(nn.Module):
    """Compose positive kinetic parameters before any rate law is evaluated.

    ``theta = exp(log(theta0) + sum_i wiring_i * delta_i)``

    No expert evaluates a reaction.  Experts only contribute parameter deltas;
    the mechanistic network consumes the single composed vector afterwards.
    Zero deltas reproduce the supplied reference parameters exactly up to the
    logarithm/exponential round trip.
    """

    def __init__(self, parameter_names: Sequence[str], base_values: Sequence[float],
                 n_features: int, n_experts: int = 8, seed: int = 0):
        super().__init__()
        if len(parameter_names) != len(base_values) or not parameter_names:
            raise ValueError("parameter_names and base_values must be non-empty and aligned")
        if len(set(parameter_names)) != len(parameter_names):
            raise ValueError("parameter_names must be unique")
        if any(float(value) <= 0.0 or not math.isfinite(float(value))
               for value in base_values):
            raise ValueError("base kinetic parameters must be finite and > 0")
        if n_features <= 0 or n_experts <= 0:
            raise ValueError("n_features and n_experts must be > 0")
        self.parameter_names = tuple(str(name) for name in parameter_names)
        self.n_features = int(n_features)
        self.n_experts = int(n_experts)
        self.register_buffer(
            "base_log_parameters",
            torch.tensor([math.log(float(value)) for value in base_values],
                         dtype=torch.float64),
        )
        self.expert_delta = nn.Parameter(
            torch.zeros(self.n_experts, len(self.parameter_names), dtype=torch.float64)
        )
        self.router = nn.Linear(self.n_features, self.n_experts, bias=True,
                                dtype=torch.float64)
        generator = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            self.router.weight.copy_(
                torch.randn(self.router.weight.shape, generator=generator,
                            dtype=torch.float64) / math.sqrt(self.n_features)
            )
            self.router.bias.zero_()

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if features.shape[-1] != self.n_features:
            raise ValueError(
                f"expected {self.n_features} features, got {features.shape[-1]}"
            )
        features = features.to(dtype=torch.float64)
        wiring = F.softmax(self.router(features), dim=-1)
        composed_delta = torch.matmul(wiring, self.expert_delta)
        parameters = torch.exp(self.base_log_parameters + composed_delta)
        return parameters, wiring

    @torch.no_grad()
    def apply_single(self, network, features: torch.Tensor) -> dict[str, float]:
        if features.ndim == 1:
            features = features.unsqueeze(0)
        if features.shape[0] != 1:
            raise ValueError("apply_single expects one cell state")
        parameters, wiring = self(features)
        values = [float(value) for value in parameters[0].cpu().tolist()]
        network.set_parameter_vector(self.parameter_names, values)
        return {
            "parameters": dict(zip(self.parameter_names, values)),
            "wiring": [float(value) for value in wiring[0].cpu().tolist()],
        }


def state_features(state, pools: Iterable[tuple[str, str]]) -> torch.Tensor:
    """Dimensionless log-concentration features for the kinetic router."""
    values = [math.log1p(max(0.0, state.concentration_mM(key))) for key in pools]
    values.extend([
        (float(state.temperature_K) - 300.0) / 20.0,
        float(state.membrane_potential_mV) / 100.0,
    ])
    return torch.tensor(values, dtype=torch.float64)
