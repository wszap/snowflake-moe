"""Validation-locked architecture comparison on a second synthetic parameter law."""
import argparse
import json
import statistics
import time
from pathlib import Path

from benchmark_kinetics import AffineExperts, N, nn, np, reference, rollout, torch


class RadialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.centres = nn.Parameter(torch.rand(4, 2)*2-1)
        self.log_precision = nn.Parameter(torch.zeros(4))

    def forward(self, x):
        return -(x.unsqueeze(-2)-self.centres).square().sum(-1)*self.log_precision.exp()


def second_law(x):
    a,b = x.unbind(-1)
    return torch.stack((.25*torch.sin(a+b), .3*torch.tanh(1.5*b-a),
                        .2*(a*a-b*b)), dim=-1)


def cases(seed):
    rng = np.random.default_rng(seed)
    x = torch.tensor(rng.uniform(-1,1,(24,2)),dtype=torch.float32)
    y = rng.uniform(.1,1.5,(len(x),N+1))
    theta = second_law(x.double()).numpy()
    gold = np.stack([reference(v,p,1e-12) for v,p in zip(y,theta)])
    return x,y,gold


@torch.inference_mode()
def measure(model, data, steps):
    x,y,gold = data
    times = []
    for repeat in range(6):
        start = time.perf_counter()
        paths = [rollout(v,model(c).double().numpy(),steps,False) for c,v in zip(x,y)]
        if repeat:
            times.append(1000*(time.perf_counter()-start)/len(y))
    paths = np.stack(paths)
    return dict(steps=steps, rmse=float(np.mean((paths-gold)**2)**.5),
                ms=statistics.median(times), min_amount=float(paths.min()),
                drift=float(abs(paths.sum(-1)-y.sum(-1)[:,None]).max()))


def sensitivity(data):
    # Central differences with respect to the three dimensionless log corrections.
    # Equal weighting, complete simulated observations. This is a local diagnostic.
    x,y,_ = data
    values = []
    for v,p in zip(y,second_law(x.double()).numpy()):
        columns = [(reference(v,p+d,1e-12)-reference(v,p-d,1e-12)).ravel()/2e-4
                   for d in np.eye(3)*1e-4]
        values.append(np.linalg.svd(np.stack(columns,axis=1),compute_uv=False).tolist())
    return values


def trial(seed):
    torch.manual_seed(seed)
    x = torch.rand(256,2)*2-1
    target = second_law(x)
    dense = nn.Sequential(nn.Linear(2,8),nn.Tanh(),nn.Linear(8,3))
    affine = AffineExperts()
    import copy
    radial = copy.deepcopy(affine)
    radial.router = RadialGate()
    models = dict(dense=dense, affine=affine, radial=radial)
    validation = cases(1000+seed)
    rows = {}
    for key,m in models.items():
        assert sum(p.numel() for p in m.parameters()) == 51
        opt = torch.optim.Adam(m.parameters(),lr=.025)
        for _ in range(400):
            opt.zero_grad()
            (m(x)-target).square().mean().backward()
            opt.step()
        candidates = [measure(m,validation,n) for n in (1,2,4)]
        feasible = [r for r in candidates if r['ms']<=.5]
        choice = min(feasible,key=lambda r:r['rmse']) if feasible else min(candidates,key=lambda r:r['ms'])
        rows[key] = dict(validation=candidates, locked_steps=choice['steps'])
    test = cases(2000+seed)
    for key,m in models.items():
        rows[key]['test'] = measure(m,test,rows[key]['locked_steps'])
    return dict(seed=seed, methods=rows, sensitivity_singular_values=sensitivity(test))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.write_text(json.dumps([trial(s) for s in range(20,25)],indent=2,
                                   allow_nan=False)+'\n',encoding='utf-8')
