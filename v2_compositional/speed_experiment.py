"""Matched CPU training curves on the project corpus, with a scaffold-matched FFN."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from dense_baseline import DenseLM
from scaffold_v3 import SnowflakeLMV3
from train_v3 import load_data
from train_v8 import build_v8
from training_contract import cosine_with_warmup


class DenseCell(nn.Sequential):
    def forward(self, x, **kwargs):
        return super().forward(x), {}


def count(model):
    return sum(p.numel() for p in model.parameters())


def make(kind, seed, vocab):
    a = SimpleNamespace(d=64, n=32, L=1, h=16, n_cells=1, seq_len=32,
                        rank=4, temp=5., n_head=4, scaffold_top_k=32,
                        select_mode="soft", shared_mult=4, seed=seed,
                        h_cell=8, k=4, chunk=1, mem_budget=256,
                        context_mode="direct", soft_sdpa=True)
    torch.manual_seed(seed)
    model = build_v8(a, vocab, "cpu")
    budget = count(model)
    if kind == "wide_base":
        # Exchange 24 private payloads and their keys for a wider shared FFN.
        a.n = 8
        a.h += (32 - a.n) * (2 * a.h_cell + 1) // 2
        torch.manual_seed(seed)
        model = build_v8(a, vocab, "cpu")
        assert count(model) == budget
    elif kind == "matched_ffn":
        width = round(count(model.layers[0][0]) / (2 * a.d))
        model.layers[0][0] = DenseCell(nn.Linear(a.d, width, bias=False),
                                       nn.SiLU(), nn.Linear(width, a.d, bias=False))
    elif kind == "dense":
        torch.manual_seed(seed)
        one = DenseLM(vocab, d=a.d, L=1, h=4, ff=1, max_len=32)
        width = 1 + round((budget - count(one)) / (2 * a.d + 1))
        torch.manual_seed(seed)
        model = DenseLM(vocab, d=a.d, L=1, h=4, ff=width, max_len=32)
    elif kind == "v3":
        torch.manual_seed(seed)
        model = SnowflakeLMV3(vocab, d=a.d, n=90, L=1, h=16, n_cells=1,
                              seq_len=32, n_head=4, select_mode="soft", seed=seed)
        model.scaffolds[0].soft_sdpa = True
    return model


def scores(model, x):
    out = model(x)
    return out[0] if isinstance(out, tuple) else out


def ce(model, x, y):
    return F.cross_entropy(scores(model, x).flatten(0, 1), y.flatten())


def run(kind, seed, vocab, batches, validation):
    model = make(kind, seed, vocab)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, betas=(.9, .95))
    model.eval()
    with torch.no_grad():
        x = validation[0][0]
        changed = x.clone()
        changed[:, 16:] = (changed[:, 16:] + 1) % vocab
        torch.testing.assert_close(scores(model, x)[:, :16], scores(model, changed)[:, :16],
                                   rtol=0, atol=0)
    curve = []
    start = time.perf_counter()
    for i, (x, y) in enumerate(batches):
        model.train()
        if kind in ("v8", "wide_base"):
            model.layers[0][0].sample_diagnostics = i % 10 == 0
        opt.param_groups[0]["lr"] = cosine_with_warmup(i, len(batches), .0003, 100)
        opt.zero_grad(set_to_none=True)
        ce(model, x, y).backward()
        opt.step()
        if (i + 1) % 100 == 0 or i + 1 == len(batches):
            model.eval()
            with torch.no_grad():
                loss = torch.stack([ce(model, *b) for b in validation]).mean().item()
            curve.append(dict(step=i+1, seconds=time.perf_counter()-start, loss=loss))
    result = dict(kind=kind, seed=seed, params=count(model), curve=curve,
                  target_seconds=next((r["seconds"] for r in curve if r["loss"] <= 2.8), None))
    if kind in ("v8", "wide_base"):
        cell = model.layers[0][0]
        with torch.no_grad():
            result["trained_gate"] = cell.gate.item()
            cell.gate.zero_()
            result["loss_without_experts"] = torch.stack([ce(model, *b) for b in validation]).mean().item()
            cell.gate.fill_(result["trained_gate"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--kinds", nargs="+", choices=["dense", "matched_ffn", "v3", "v8", "wide_base"],
                   default=["dense", "v3", "v8", "matched_ffn"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    get, vocab = load_data("data_25mb.txt", 32, 2)
    torch.manual_seed(120000)
    validation = [get("val") for _ in range(20)]
    rows = []
    for seed in range(args.seeds):
        torch.manual_seed(130000 + seed)
        batches = [get("train") for _ in range(args.steps)]
        kinds = args.kinds
        rotation = seed % len(kinds)
        for kind in kinds[rotation:] + kinds[:rotation]:
            row = run(kind, seed, vocab, batches, validation)
            rows.append(row)
            args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(kind, seed, row["curve"][-1], flush=True)
