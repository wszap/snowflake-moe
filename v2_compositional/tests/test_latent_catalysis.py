import unittest

from latent_catalysis import N, ReactionExperts, cpu_path, np, path, torch


class LatentTests(unittest.TestCase):
    def test_zero_allocation_recovers_common_path(self):
        model = ReactionExperts()
        x = torch.tensor([[.1, .8], [-.4, .3]])
        y = torch.linspace(.2, 1., 2*(N+1),dtype=torch.double).reshape(2,-1)
        theta = model(x)
        torch.testing.assert_close(path(y,theta),path(y,theta[:,:3]))

    def test_nonzero_axis_gradient_and_independent_fast_path(self):
        model = ReactionExperts()
        with torch.no_grad():
            model.preference.fill_(.6)
        y = torch.linspace(.2, 1., N+1,dtype=torch.double)[None,:]
        theta = model(torch.tensor([[.2,.3]]))
        trajectory = path(y,theta)
        trajectory[0,-1,3].backward()
        self.assertGreater(model.axis.grad.norm().item(),0.)
        fast = cpu_path(y.numpy(),theta.detach().numpy())
        np.testing.assert_allclose(fast,trajectory.detach().numpy(),atol=1e-12,rtol=0)
        self.assertLess(abs(fast.sum(-1)-float(y.sum())).max(),1e-12)
