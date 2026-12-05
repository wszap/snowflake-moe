"""CPU benchmark of kinetic parameter composition on a closed abstract network.

Twelve intracellular isomers A0..A11 exchange a conserved moiety around a
ring. A thirteenth pool holds extracellular A0. Fixed equal volumes make
amounts numerically proportional to concentrations. All constants, context
features and training targets are synthetic. No organism data are used.
"""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp
import torch
from torch import nn


def teacher(x):
    a, b = x.unbind(-1)
    return torch.stack((.35*a + .2*a*b, .4*b - .15*a*a,
                        .3*torch.sin(2*a-b)), dim=-1)


class Experts(nn.Module):
    def __init__(self, k, sparse):
        super().__init__()
        self.router = nn.Linear(2, k)
        self.offset = nn.Parameter(torch.randn(k, 3) * .1)
        self.base = nn.Parameter(torch.zeros(3))
        self.sparse = sparse

    def forward(self, x):
        logits = self.router(x)
        if self.sparse:
            values, indices = logits.topk(2, dim=-1)
            delta = (values.softmax(-1).unsqueeze(-1) * self.offset[indices]).sum(-2)
        else:
            delta = logits.softmax(-1) @ self.offset
        return self.base + delta


class AffineExperts(nn.Module):
    """Mix four 3-by-3 affine maps, then apply one map to the context."""
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(2, 4)
        self.maps = nn.Parameter(torch.randn(4, 9) * .1)
        self.base = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        weights = self.router(x).softmax(-1)
        matrix = (weights @ self.maps).reshape(*x.shape[:-1], 3, 3)
        features = torch.cat((x, torch.ones_like(x[..., :1])), dim=-1)
        return self.base + (matrix @ features.unsqueeze(-1)).squeeze(-1)


N = 12
S = np.zeros((N+1, N+1))
for i in range(N):
    S[i, i], S[(i+1) % N, i] = -1, 1
S[-1, -1], S[0, -1] = -1, 1
V = np.linspace(.12, .6, N)
K = np.linspace(.4, .9, N)
T = np.arange(9, dtype=float)


def rhs(log_correction):
    vmax, km, transport = np.exp(log_correction[:3])
    if len(log_correction) == 4:
        # Fixed synthetic reaction classes; conserve the sum of capacities.
        allocation = 1 + np.tanh(log_correction[3]) * np.where(np.arange(N)%2, -1, 1)
        vmax = vmax * allocation / np.average(allocation, weights=V)
    elif len(log_correction) == 3+N:
        allocation = 1 + np.asarray(log_correction[3:])
        if np.any(allocation <= 0):
            raise ValueError("reaction capacities must be positive")
        vmax = vmax * allocation / np.average(allocation, weights=V)
    elif len(log_correction) != 3:
        raise ValueError("expected three kinetic corrections and optional allocation")
    def derivative(t, y):
        flux = np.empty(N+1)
        flux[:-1] = (V*vmax) * y[:-1] / (K*km + y[:-1])
        flux[-1] = .3*transport*(y[-1]-y[0])
        return S @ flux
    return derivative


def reference(y, theta, tol):
    sol = solve_ivp(rhs(theta), (T[0], T[-1]), y, method='DOP853', t_eval=T,
                    rtol=tol, atol=tol*.01)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.T


def project(y, total):
    # Euclidean projection onto nonnegative amounts with fixed total.
    u = np.sort(y)[::-1]
    shifts = (np.cumsum(u)-total)/np.arange(1, len(u)+1)
    return np.maximum(y-shifts[np.flatnonzero(u > shifts)[-1]], 0.)


def rollout(y, theta, steps, projected):
    f, total, h = rhs(theta), y.sum(), 1./steps
    path = [y]
    for _ in T[1:]:
        for _ in range(steps):
            y = y + h*f(0., y + .5*h*f(0., y))
            if projected:
                y = project(y, total)
        path.append(y)
    return np.array(path)


def batch_midpoint(y, theta, steps, projected=False):
    """Advance independent three-correction networks on their shared time grid."""
    if y.ndim != 2 or y.shape[1] != N+1 or theta.shape != (len(y), 3):
        raise ValueError("expected [cases, N+1] amounts and [cases, 3] log corrections")
    if steps < 1:
        raise ValueError("steps must be positive")
    total = y.sum(1, keepdims=True)
    vmax, km, transport = np.exp(theta).T[:, :, None]
    capacity, half = V * vmax, K * km

    def velocity(state):
        inner = state[:, :-1]
        flux = capacity * inner / (half + inner)
        exchange = .3 * transport * (state[:, -1:] - state[:, :1])
        return np.concatenate((flux, exchange), axis=1) @ S.T

    path = [y]
    for interval in np.diff(T):
        dt = interval / steps
        for _ in range(steps):
            y = y + dt * velocity(y + .5 * dt * velocity(y))
            if projected:
                ranked = np.sort(y, axis=1)[:, ::-1]
                shifts = (np.cumsum(ranked, axis=1) - total) / np.arange(1, N+2)
                last = (ranked > shifts).sum(axis=1, keepdims=True) - 1
                y = np.maximum(y - np.take_along_axis(shifts, last, axis=1), 0.)
        path.append(y)
    return np.stack(path, axis=1)


def benchmark(seed, affine=False, batched=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train = torch.rand(256, 2)*2-1
    test = torch.from_numpy(rng.uniform(-1, 1, (12, 2))).float()
    initials = rng.uniform(.1, 1.5, (len(test), N+1))
    truth = teacher(test.double()).numpy()
    gold = np.stack([reference(y, p, 1e-12) for y,p in zip(initials,truth)])
    models = {'dense': nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 3)),
              'top2': Experts(8, True), 'compose': Experts(8, False)}
    if affine:
        models['affine'] = AffineExperts()
    counts = {k: sum(p.numel() for p in m.parameters()) for k,m in models.items()}
    assert len(set(counts.values())) == 1
    target = teacher(train)
    train_times = {}
    for key, model in models.items():
        opt = torch.optim.Adam(model.parameters(), lr=.025)
        start = time.perf_counter()
        for _ in range(400):
            opt.zero_grad()
            (model(train)-target).square().mean().backward()
            opt.step()
        train_times[key] = time.perf_counter()-start

    rows = []
    diagnostics = {}
    with torch.inference_mode():
        for name, model in models.items():
            pred = model(test).double().numpy()
            diagnostics[name] = dict(zip(('Vmax','Km','transport'),
                np.sqrt(np.mean((pred-truth)**2, axis=0)).tolist()))
    for method in ['reference', *models, 'compose_projected','oracle_midpoint']:
        for steps in ([0] if method=='reference' else [1, 2, 4]):
            durations = []
            with torch.inference_mode():
                for rep in range(6):  # warm-up + five end-to-end repetitions
                    start = time.perf_counter()
                    paths = []
                    if batched and steps:
                        if method == "oracle_midpoint":
                            params = teacher(test.double()).numpy()
                        else:
                            params = models[method.removesuffix('_projected')](test).double().numpy()
                        paths = batch_midpoint(initials, params, steps, method.endswith('_projected'))
                    else:
                        for x,y in zip(test,initials):
                            if method in ('oracle_midpoint','reference'):
                                p = teacher(x.double()).numpy()
                            else:
                                p = models[method.removesuffix('_projected')](x).double().numpy()
                            paths.append(reference(y,p,1e-10) if not steps else
                                         rollout(y,p,steps,method.endswith('_projected')))
                    if rep:
                        durations.append(1000*(time.perf_counter()-start)/len(test))
            paths = np.stack(paths)
            rows.append(dict(method=method, substeps_per_second=steps or None,
                mean_absolute_error=float(np.abs(paths-gold).mean()),
                max_absolute_error=float(np.abs(paths-gold).max()),
                rmse=float(np.sqrt(np.mean((paths-gold)**2))),
                median_ms_per_case=statistics.median(durations),
                max_mass_drift=float(abs(paths.sum(-1)-initials.sum(-1)[:,None]).max()),
                min_amount=float(paths.min())))
    # Exploratory operating points on the measured grid, without interpolation.
    budgets = {}
    for method in dict.fromkeys(row['method'] for row in rows):
        trials = [row for row in rows if row['method'] == method]
        budgets[method] = dict(
            fastest_ms_at_rmse_le_005=min((r['median_ms_per_case'] for r in trials
                                           if r['rmse'] <= .005), default=None),
            lowest_rmse_at_ms_le_05=min((r['rmse'] for r in trials
                                         if r['median_ms_per_case'] <= .5), default=None))
    return dict(seed=seed, parameters=counts, log_parameter_rmse=diagnostics,
                training_seconds=train_times, results=rows,
                exploratory_matched_budgets=budgets)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--affine', action='store_true')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0,1,2])
    parser.add_argument('--batched', action='store_true', help='batch independent midpoint trajectories')
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = dict(platform=platform.system(), torch=torch.__version__, scipy=scipy.__version__,
                  train_cases=256, test_cases_per_seed=12,
                  batched=args.batched, seeds=[benchmark(s, args.affine, args.batched) for s in args.seeds])
    content = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(content+'\n', encoding='utf-8')
    else:
        print(content)
