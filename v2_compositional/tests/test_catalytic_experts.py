import unittest

from enzyme_experts import CatalyticExperts, path, torch
from benchmark_kinetics import AffineExperts, N, V, rhs
import numpy as np


class CatalyticTests(unittest.TestCase):
    def test_initialization_preserves_shared_model(self):
        new = CatalyticExperts()
        old = AffineExperts()
        old.load_state_dict({k:v for k,v in new.state_dict().items() if k != 'preference'})
        x = torch.tensor([[.2,-.4],[-.1,.7]])
        y = torch.linspace(.2,1.5,N+1,dtype=torch.double).repeat(2,1)
        torch.testing.assert_close(path(y,new(x)),path(y,old(x)))
        path(y,new(x))[:,-1,0].sum().backward()
        self.assertGreater(new.preference.grad.norm().item(),0.)

    def test_enzyme_budget_at_saturation(self):
        # At equal, saturating concentrations, transport vanishes and each
        # ring edge approaches its allocated capacity. Check the resulting flux divergence.
        y = np.full(N+1,1e12)
        for contrast in (-2.,0.,2.):
            weights = 1+np.tanh(contrast)*np.where(np.arange(N)%2,-1,1)
            capacity = V*weights*(V.sum()/(V*weights).sum())
            change = rhs([0.,0.,0.,contrast])(0.,y)
            np.testing.assert_allclose(change[:-1],np.roll(capacity,1)-capacity,atol=2e-12)
            self.assertAlmostEqual(change.sum(),0.)
