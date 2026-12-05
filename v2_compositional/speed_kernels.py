"""Forward/backward equivalence and synchronized CPU/GPU kernel timings."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from composable_expert import ComposableExpert
from scaffold_v3 import Scaffold


def measure(module, x, forward, device):
    def step():
        module.zero_grad(set_to_none=True)
        x.grad = None
        y = forward(x)
        y.square().mean().backward()
        return y

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    step()
    sync()
    times = []
    for _ in range(9):
        start = time.perf_counter()
        y = step()
        sync()
        times.append(1000*(time.perf_counter()-start))
    tensors = [y, x.grad] + [p.grad for p in module.parameters() if p.grad is not None]
    return statistics.median(times), [v.detach().clone() for v in tensors]


def sweep(device):
    rows = []
    for length in (32, 128):
        for batch in (2, 16):
            x = torch.randn(batch, length, 64, device=device, requires_grad=True)
            cell = ComposableExpert(64, 32, h=16, h_cell=8, k=4,
                                    chunk_size=1, seq_len=length).to(device)
            cell.gate.data.fill_(.3)
            scaffold = Scaffold(64, 4, select_mode="soft").to(device).eval()
            for family, modes in [("expert", ("gather_diag", "gather", "grouped")),
                                  ("scaffold", ("manual", "sdpa"))]:
                ref = None
                for mode in modes:
                    if family == "expert":
                        cell.dispatch = "grouped" if mode == "grouped" else "gather"
                        cell.sample_diagnostics = mode == "gather_diag"
                        ms, values = measure(cell, x, lambda a: cell(a.flatten(0, 1))[0], device)
                    else:
                        scaffold.soft_sdpa = mode == "sdpa"
                        ms, values = measure(scaffold, x, scaffold, device)
                    if ref is None:
                        ref = values
                    assert len(ref) == len(values)
                    for a, b in zip(values, ref):
                        torch.testing.assert_close(a, b, atol=3e-6, rtol=1e-4)
                    rows.append(dict(batch=batch, length=length, mode=mode, ms=ms,
                                     max_abs_delta=max((a-b).abs().max().item()
                                                       for a,b in zip(values,ref))))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    device = torch.device(args.device)
    args.out.write_text(json.dumps(sweep(device), indent=2), encoding="utf-8")
