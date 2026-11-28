"""Fit kinetic maps using only synthetic partial observations after initialization."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from audit_kinetics import second_law
from benchmark_kinetics import AffineExperts, K, N, S, V, reference, rollout


OBS = [0, 5, 12]
HIDDEN = [i for i in range(N+1) if i not in OBS]
TIMES = [2, 4, 8]
MATRIX, VM, KM = (torch.from_numpy(a.copy()) for a in (S.T, V, K))


def path(y, theta):
    """Batched midpoint integration, fixed 0.5 s, with gradients to the map."""
    vmax, km, permeability = theta[:,:3].double().exp().split(1, dim=-1)
    if theta.shape[-1] == 4:
        sign = VM.new_tensor([1., -1.]).repeat(N//2)
        allocation = 1 + theta[:,3:].double().tanh()*sign
        vmax = vmax * allocation / ((allocation*VM).sum(-1,keepdim=True)/VM.sum())
    elif theta.shape[-1] == 3+N:
        allocation = 1 + theta[:,3:].double()
        vmax = vmax * allocation / ((allocation*VM).sum(-1,keepdim=True)/VM.sum())
    elif theta.shape[-1] != 3:
        raise ValueError("invalid number of kinetic corrections")
    capacity, half_saturation = VM*vmax, KM*km
    def rate(state):
        inner = state[:, :-1]
        transport = .3*permeability*(state[:, -1:] - inner[:, :1])
        return torch.cat((capacity*inner/(half_saturation+inner), transport), dim=-1) @ MATRIX
    rows = [y]
    for _ in range(8):
        for _ in range(2):
            y = y + .5*rate(y+.25*rate(y))
        rows.append(y)
    return torch.stack(rows, dim=1)


def dataset(seed, size, *, test=False, law=second_law, obs=OBS, noise=.01):
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.uniform(-1, 1, (size, 2))).float()
    initial = rng.uniform(.1, 1.5, (size, N+1))
    truth = law(x.double()).numpy()
    gold = np.stack([reference(y,p,1e-12) for y,p in zip(initial,truth)])
    if test:
        return x, torch.from_numpy(initial), torch.from_numpy(gold)
    observed = gold[:, TIMES]
    if np.ndim(obs) == 2:
        observed = np.take_along_axis(observed, np.asarray(obs)[:,None,:], axis=2)
    else:
        observed = observed[:,:,obs]
    noisy = observed + rng.normal(0., noise, observed.shape)
    return x, torch.from_numpy(initial), torch.from_numpy(noisy)


def loss(model, data, obs=OBS):
    x, y, noisy = data[:3]
    predicted = path(y,model(x))[:, TIMES]
    if len(data) == 4:
        predicted = predicted.gather(2,data[3][:,None,:].expand(-1,len(TIMES),-1))
    else:
        predicted = predicted[:,:,obs]
    return (predicted-noisy).square().mean()


def train(model, data, validation, obs=OBS):
    optimizer = torch.optim.Adam(model.parameters(), lr=.015)
    best = float('inf')
    for epoch in range(1,161):
        optimizer.zero_grad()
        loss(model,data,obs).backward()
        optimizer.step()
        if epoch % 20 == 0:
            with torch.no_grad():
                score = loss(model,validation,obs).item()
            if score < best:
                best = score
                checkpoint = copy.deepcopy(model.state_dict())
                selected = epoch
    model.load_state_dict(checkpoint)
    return selected


@torch.inference_mode()
def evaluate(model, data, obs=OBS):
    x,y,gold = data
    elapsed = []
    for rep in range(8):
        start = time.perf_counter()
        trajectory = path(y,model(x))
        if rep:
            elapsed.append((time.perf_counter()-start)*1000)
    err = trajectory[:,1:] - gold[:,1:]
    hidden = [i for i in range(N+1) if i not in obs]
    return dict(hidden_rmse=err[:,:,hidden].square().mean().sqrt().item(),
                observed_rmse=err[:,:,obs].square().mean().sqrt().item(),
                batch_ms=float(np.median(elapsed)), min_amount=trajectory.min().item(),
                mass_drift=(trajectory.sum(-1)-y.sum(-1)[:,None]).abs().max().item())


def experiment(seed):
    torch.manual_seed(seed)
    data = dataset(seed,96)
    validation = dataset(seed+1000,24)
    models = dict(affine=AffineExperts(), dense=nn.Sequential(
        nn.Linear(2,8), nn.Tanh(), nn.Linear(8,3)))
    epochs = {name:train(m,data,validation) for name,m in models.items()}
    # Paired inference ablation: preserve the mean training allocation,
    # remove only its dependence on the individual context.
    fixed = copy.deepcopy(models['affine'])
    with torch.no_grad():
        mean_weights = fixed.router(data[0]).softmax(-1).mean(0)
        fixed.router.weight.zero_()
        fixed.router.bias.copy_(mean_weights.log())
    models['fixed_gate'] = fixed
    test = dataset(seed+2000,32,test=True)
    return dict(seed=seed, epochs=epochs,
                metrics={name:evaluate(m,test) for name,m in models.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    y = torch.linspace(.15,1.3,N+1,dtype=torch.float64)
    p = torch.tensor([.2,-.1,.15],dtype=torch.float64)
    np.testing.assert_allclose(path(y[None],p[None])[0].numpy(),
                               rollout(y.numpy(),p.numpy(),2,False),atol=1e-12,rtol=0)
    result = [experiment(seed) for seed in range(40,45)]
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
