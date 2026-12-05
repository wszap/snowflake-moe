import unittest

import numpy as np
import torch

from benchmark_kinetics import N, batch_midpoint, rollout
from composable_expert import ComposableExpert


class SpeedPaths(unittest.TestCase):
    def test_per_expert_gates_match_all_dispatch_paths(self):
        torch.manual_seed(22)
        cell = ComposableExpert(8, 9, h=6, h_cell=4, k=3, chunk_size=1,
                                gate_mode="per_expert", tau_learnable=True)
        with torch.no_grad():
            cell.gate.copy_(torch.linspace(-.5, .5, cell.n))
        x = torch.randn(12, 8)
        results = []
        for dispatch, budget in (("gather", 128), ("gather", 0), ("grouped", 128)):
            cell.dispatch, cell.mem_budget_mb = dispatch, budget
            cell.zero_grad(set_to_none=True)
            y = cell(x)[0]
            y.square().mean().backward()
            results.append((y.detach(), cell.gate.grad.clone(), cell.E1.grad.clone()))
        for other in results[1:]:
            for ref, actual in zip(results[0], other):
                torch.testing.assert_close(ref, actual)

    def test_batched_projection(self):
        rng = np.random.default_rng(131)
        y = rng.uniform(.01, 1., (5, N+1))
        params = rng.uniform(-.25, .25, (5, 3))
        for projected in (False, True):
            expected = np.stack([rollout(a, p, 2, projected) for a, p in zip(y, params)])
            actual = batch_midpoint(y, params, 2, projected)
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    def test_sampled_routing_overrides(self):
        torch.manual_seed(471)
        x = torch.randn(12, 8)
        cell = ComposableExpert(8, 9, h=6, h_cell=4, k=3, chunk_size=1)
        with torch.no_grad():
            cell.gate.fill_(.4)
        for renorm, minimum in ((True, 0), (False, 0), (True, 4)):
            cell.renorm, cell.min_eff_organs = renorm, minimum
            for args in ({}, {"perm": torch.randperm(12)}, {"force_mix": torch.rand(9)}):
                cell.sample_diagnostics, cell.dispatch = True, "gather"
                ref = cell(x, **args)[0]
                cell.sample_diagnostics, cell.dispatch = False, "grouped"
                result, info = cell(x, **args)
                torch.testing.assert_close(result, ref)
                self.assertEqual(info, {})
