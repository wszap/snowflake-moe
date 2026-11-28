"""Infer one latent capacity-allocation axis from anonymous sparse observations."""
import argparse
import copy
import json
import time
from pathlib import Path

from enzyme_experts import CatalyticExperts, heterogeneous
from benchmark_kinetics import N, S, V, K, torch, nn, np
from sparse_kinetics import path, dataset, train, evaluate


class ReactionExperts(CatalyticExperts):
    def __init__(self):
        super().__init__()
        self.axis = nn.Parameter(.3*torch.randn(N))

    def forward(self, x):
        raw = super().forward(x)
        modulation = raw[...,3:].double().tanh()*self.axis.double().tanh()
        return torch.cat((raw[...,:3],modulation),dim=-1)


def cpu_path(initial, theta):
    """Inference-only batched midpoint, same 16 steps and FP64 arithmetic as training."""
    theta = np.asarray(theta,dtype=np.float64)
    vmax,km,transport = np.exp(theta[:,:3]).T[:,:,None]
    allocation = 1 + theta[:,3:]
    cap = V*vmax*allocation / np.average(allocation,weights=V,axis=1)[:,None]
    half = K*km
    flux = np.empty_like(initial)
    def rate(y):
        inner = y[:,:-1]
        flux[:,:-1] = cap*inner/(half+inner)
        flux[:,-1:] = .3*transport*(y[:,-1:]-y[:,:1])
        return flux @ S.T
    y = initial
    rows = [y]
    for _ in range(8):
        for _ in range(2):
            y = y + .5*rate(y+.25*rate(y))
        rows.append(y)
    return np.stack(rows,axis=1)


@torch.inference_mode()
def paired_timing(model, test):
    x,y,_ = test
    def run(fast):
        theta = model(x)
        return cpu_path(y.numpy(),theta.numpy()) if fast else path(y,theta).numpy()
    gap = float(abs(run(True)-run(False)).max())
    assert gap < 1e-11
    times = {False:[],True:[]}
    for i in range(20):
        for fast in ([True,False] if i%2 else [False,True]):
            start = time.perf_counter_ns()
            run(fast)
            times[fast].append((time.perf_counter_ns()-start)/1e6)
    return dict(max_gap=gap,numpy_ms=float(np.median(times[True])),
                torch_ms=float(np.median(times[False])))


def trial(seed):
    torch.manual_seed(seed)
    # Only the data generator and the labelled upper-bound control see this key.
    key = torch.tensor(np.random.default_rng(seed+3100).permutation([1.,-1.]*(N//2)))
    def law(x):
        raw = heterogeneous(x)
        return torch.cat((raw[:,:3],raw[:,3:].tanh()*key),dim=-1)
    def sample(offset,n,test=False):
        return dataset(seed+offset,n,test=test,law=law,obs=[0,5,12],noise=.01)
    data,val = sample(0,96),sample(1000,24)
    latent = ReactionExperts()
    random_axis = copy.deepcopy(latent)
    random_axis.axis.requires_grad_(False)
    oracle = copy.deepcopy(latent)
    with torch.no_grad():
        oracle.axis.copy_(10*key)
    oracle.axis.requires_grad_(False)
    models = dict(latent=latent,frozen=random_axis,known=oracle,old=CatalyticExperts())
    rotating = copy.deepcopy(latent)
    epochs = {k:train(m,data,val) for k,m in models.items()}
    def panels(offset,n):
        idx = (np.arange(n)[:,None]+np.array([0,5,12])) % (N+1)
        batch = dataset(seed+offset,n,law=law,obs=idx,noise=.01)
        return (*batch,torch.from_numpy(idx).long())
    epochs['rotating'] = train(rotating,panels(0,96),panels(1000,24))
    models['rotating'] = rotating
    test = sample(2000,32,True)
    axis = latent.axis.detach().double().tanh().numpy()
    return dict(seed=seed, epochs=epochs, metrics={k:evaluate(m,test) for k,m in models.items()},
                absolute_axis_correlation=float(abs(np.corrcoef(axis,key.numpy())[0,1])),
                rotating_correlation=float(abs(np.corrcoef(rotating.axis.detach().tanh().numpy(),key.numpy())[0,1])),
                timing=paired_timing(latent,test))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.out.write_text(json.dumps([trial(s) for s in range(60,65)],indent=2,
                                   allow_nan=False)+'\n',encoding='utf-8')
