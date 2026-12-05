"""Compare integration cost at identical learned parameters and observation times."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp
from benchmark_kinetics import AffineExperts, N, T, batch_midpoint, reference, rhs, rollout, teacher


def experiment(seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.rand(256, 2) * 2 - 1
    model = AffineExperts()
    opt = torch.optim.Adam(model.parameters(), lr=.025)
    target = teacher(x)
    for _ in range(400):
        opt.zero_grad()
        (model(x) - target).square().mean().backward()
        opt.step()
    context = torch.tensor(rng.uniform(-1, 1, (12, 2)), dtype=torch.float)
    initial = rng.uniform(.1, 1.5, (len(context), N+1))
    truth = teacher(context.double()).numpy()
    gold = np.stack([reference(y, p, 1e-12) for y, p in zip(initial, truth)])
    with torch.inference_mode():
        params = model(context).double().numpy()
        same = np.stack([reference(y, p, 1e-12) for y, p in zip(initial, params)])
        rows = []
        for method, settings in [("scalar", [1, 2, 4]), ("batch", [1, 2, 4]),
                                 ("RK45", [1e-3, 1e-5, 1e-8]),
                                 ("DOP853", [1e-3, 1e-5, 1e-8])]:
            for setting in settings:
                times = []
                for rep in range(6):
                    start = time.perf_counter()
                    p = model(context).double().numpy()
                    if method in ("scalar", "batch"):
                        nfev = 2 * setting * (len(T)-1)
                        paths = (batch_midpoint(initial, p, setting) if method == "batch" else
                                 np.stack([rollout(y, q, setting, False) for y, q in zip(initial, p)]))
                    else:
                        sols = [solve_ivp(rhs(q), (T[0], T[-1]), y, method=method, t_eval=T,
                                          atol=setting*.01, rtol=setting) for y, q in zip(initial, p)]
                        if not all(s.success for s in sols):
                            raise RuntimeError("integration failed")
                        paths = np.stack([s.y.T for s in sols])
                        nfev = float(np.mean([s.nfev for s in sols]))
                    elapsed = time.perf_counter()-start
                    if rep:
                        times.append(elapsed*1000/len(context))
                if method == "batch":
                    scalar = np.stack([rollout(y, q, setting, False) for y, q in zip(initial, p)])
                    np.testing.assert_allclose(paths, scalar, atol=1e-12, rtol=1e-12)
                rows.append(dict(method=method, setting=setting, nfev_per_case=nfev,
                                 ms_per_case=statistics.median(times),
                                 integration_rmse=float(np.mean((paths-same)**2)**.5),
                                 total_rmse=float(np.mean((paths-gold)**2)**.5),
                                 min_amount=float(paths.min()),
                                 mass_drift=float(abs(paths.sum(-1)-initial.sum(-1)[:, None]).max())))
    return dict(seed=seed, results=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.write_text(json.dumps([experiment(s) for s in (10, 11, 12)], indent=2),
                        encoding="utf-8")
