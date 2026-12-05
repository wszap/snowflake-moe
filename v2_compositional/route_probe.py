"""
route_probe.py — 路由信息量与专家净贡献裁决
============================================
问题：v8 把专家各自 silu 后加权（等效宽度 k*h_cell），为何容量试验显示
      "给专家加宽几乎无效、给共享层加宽才有效"？

两个可直接量化的裁决量（同一训练好的 checkpoint，不重训）：
  A. 专家净贡献      L(gate=0)  vs  L(learned)      —— 专家到底贡献多少
  B. 路由信息量      L(uniform) vs  L(random) vs L(learned)
                     若 L(uniform) <= L(learned)，则路由未学到任何分工，
                     有效条件自由度=1，k*h_cell 只是固定随机投影的宽度。

用法：python route_probe.py [steps] [seeds]
输出：route_probe.json
"""
import json
import sys
import time

import torch
import torch.nn.functional as F

import switch_ablation as SA
from train_v3 import load_data
from training_contract import cosine_with_warmup
from composable_expert import ComposableExpert

DATA = "data_25mb.txt"
SEQ, BS = 32, 2
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 2
N_RANDOM = 3


# ------------------------------------------------------------ 捕获 wiring
CAP = {}
_orig_forward = ComposableExpert.forward


def _probe_forward(self, x, perm=None, force_mix=None):
    out, info = _orig_forward(self, x, perm=perm, force_mix=force_mix)
    CAP["info"] = info
    return out, info


ComposableExpert.forward = _probe_forward


def logits_of(model, x, force_mix=None):
    out = model(x, force_mix=force_mix) if force_mix is not None else model(x)
    return out[0] if isinstance(out, tuple) else out


def val_loss(model, val, force_mix=None):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for x, y in val:
            lg = logits_of(model, x, force_mix)
            tot += float(F.cross_entropy(lg.flatten(0, 1), y.flatten()))
    return tot / len(val)


def uniform_mix(n):
    return torch.full((n,), 1.0 / n)


def random_mix(n, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.rand(n, generator=g)
    return w / w.sum()


def wiring_stats(n):
    info = CAP.get("info") or {}
    w = info.get("wiring")
    if w is None:
        return {}
    w = w.detach().float()
    mx = w.max(-1).values
    ent = -(w.clamp_min(1e-12).log() * w).sum(-1)
    wc = w - w.mean(0, keepdim=True)
    s = torch.linalg.svdvals(wc)
    ratio = float((s.sum() ** 2) / (s ** 2).sum().clamp_min(1e-12))
    top_share = float((w.max(-1).indices.bincount(minlength=n).float() / w.shape[0])
                      .max())
    return dict(max_weight_mean=float(mx.mean()),
                entropy_mean=float(ent.mean()),
                entropy_max=float(torch.tensor(float(n)).log()),
                eff_rank=ratio, top_expert_share=top_share,
                eff_organs=float(info.get("eff_organs", float("nan"))),
                mix_sharp=float(info.get("mix_sharp", float("nan"))))


def train(model, batches, steps):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .95))
    cells = SA.payloads(model)
    for i, (x, y) in enumerate(batches[:steps]):
        model.train()
        for c in cells:
            c.sample_diagnostics = True
        opt.param_groups[0]["lr"] = cosine_with_warmup(i, steps, 3e-4, 100)
        opt.zero_grad(set_to_none=True)
        SA.ce(model, x, y).backward()
        opt.step()
    model.eval()
    return model


def main():
    torch.set_num_threads(1)
    GET, VOCAB = load_data(DATA, SEQ, BS)
    torch.manual_seed(120000)
    VAL = [GET("val") for _ in range(20)]
    torch.manual_seed(130000)
    TRAIN = [GET("train") for _ in range(STEPS)]

    rows = []
    for seed in range(NSEED):
        t0 = time.perf_counter()
        model = SA.build(seed, VOCAB, "gather", False)
        model = train(model, TRAIN, STEPS)
        secs = time.perf_counter() - t0
        cells = SA.payloads(model)
        cell = cells[0]
        n, k, hc = cell.n, cell.k, cell.h_cell

        learned = val_loss(model, VAL)
        CAP.clear()
        logits_of(model, VAL[0][0])
        wstat = wiring_stats(n)

        SA.set_gate(model, 0.0)
        gate0 = val_loss(model, VAL)
        SA.set_gate(model, float(cell.gate.detach().mean()) or 1.0)

        uni = val_loss(model, VAL, uniform_mix(n))
        rnd = [val_loss(model, VAL, random_mix(n, 900 + r)) for r in range(N_RANDOM)]

        row = dict(seed=seed, steps=STEPS, seconds=secs, params=SA.count(model),
                   k=k, h_cell=hc, n=n,
                   composed_width=k * hc + cell.h,
                   val_gate0=gate0, val_learned=learned, val_uniform=uni,
                   val_random=sum(rnd) / len(rnd), val_random_all=rnd,
                   expert_gain=gate0 - learned,
                   route_gain=uni - learned,
                   uniform_minus_random=uni - sum(rnd) / len(rnd),
                   gate=float(cell.gate.detach().mean()), **wstat)
        rows.append(row)
        print("seed=%d  gate0=%.5f learned=%.5f uniform=%.5f random=%.5f  "
              "expert_gain=%+.5f route_gain=%+.5f eff_rank=%.2f top_share=%.2f "
              "%.1fs"
              % (seed, gate0, learned, uni, row["val_random"],
                 row["expert_gain"], row["route_gain"],
                 row["eff_rank"], row["top_expert_share"], secs), flush=True)

    import pathlib
    pathlib.Path("route_probe.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8")
    print("\n[saved] route_probe.json")


if __name__ == "__main__":
    main()
