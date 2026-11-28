"""Test allocation of a finite catalytic capacity on anonymous synthetic reactions."""
import argparse
import copy
import json
from pathlib import Path

from audit_kinetics import second_law
from benchmark_kinetics import AffineExperts, N, nn, np, rollout, torch
from sparse_kinetics import dataset, evaluate, path, train


class CatalyticExperts(AffineExperts):
    """Compose kinetic maps and a signed allocation preference using the same gate."""
    def __init__(self):
        super().__init__()
        self.preference = nn.Parameter(torch.zeros(4))

    def forward(self, x):
        weights = self.router(x).softmax(-1)
        maps = (weights @ self.maps).reshape(*x.shape[:-1], 3, 3)
        features = torch.cat((x, torch.ones_like(x[..., :1])), -1)
        common = self.base + (maps @ features.unsqueeze(-1)).squeeze(-1)
        return torch.cat((common, (weights @ self.preference).unsqueeze(-1)), -1)


class DenseControl(nn.Module):
    def __init__(self):
        super().__init__()
        self.common = nn.Sequential(nn.Linear(2,8), nn.Tanh(), nn.Linear(8,3))
        self.preference = nn.Linear(3,1)

    def forward(self,x):
        common = self.common(x)
        return torch.cat((common,self.preference(common)), -1)


def heterogeneous(x):
    a,b = x.unbind(-1)
    contrast = .45*torch.sin(a-1.5*b) + .12*a*b
    return torch.cat((second_law(x),contrast.unsqueeze(-1)), -1)


def trial(seed,obs,noise,law):
    torch.manual_seed(seed)
    def sample(offset,size,test=False):
        return dataset(seed+offset,size,test=test,law=law,obs=obs,noise=noise)
    training, validation = sample(0,96), sample(1000,24)
    catalytic = CatalyticExperts()
    old = AffineExperts()
    old.load_state_dict({k:v for k,v in catalytic.state_dict().items() if k!='preference'})
    models = dict(shared=old, catalytic=catalytic, dense=DenseControl())
    counts = {k:sum(p.numel() for p in m.parameters()) for k,m in models.items()}
    assert counts == dict(shared=51,catalytic=55,dense=55)
    epochs = {k:train(m,training,validation,obs) for k,m in models.items()}
    disabled = copy.deepcopy(catalytic)
    with torch.no_grad():
        disabled.preference.zero_()
    models['allocation_off'] = disabled
    test = sample(2000,32,True)
    return dict(seed=seed,obs=obs,noise=noise,law=law.__name__,counts=counts,epochs=epochs,
                metrics={k:evaluate(m,test,obs) for k,m in models.items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    y = torch.linspace(.2,1.4,N+1,dtype=torch.double)
    p = torch.tensor([.2,-.1,.15,.4],dtype=torch.double)
    np.testing.assert_allclose(path(y[None],p[None])[0],rollout(y.numpy(),p.numpy(),2,False),
                               atol=1e-12,rtol=0)
    torch.testing.assert_close(path(y[None],p[None,:3]),path(y[None],(p*torch.tensor([1,1,1,0]))[None]))
    runs = [trial(s,obs,noise,law) for s in range(50,53) for obs,noise,law in (
        ([0,5,12],.01,second_law), ([0,5,12],.01,heterogeneous),
        ([1,6,11],.01,heterogeneous), ([1,6,11],.03,heterogeneous))]
    args.out.write_text(json.dumps(runs,indent=2,allow_nan=False)+'\n',encoding='utf-8')
