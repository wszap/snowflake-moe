"""Independent on/off switches for the three v8 engineering changes.

Three orthogonal switches exist in the v8 training entry:

  * ``dispatch``      gather (one gather of all k payloads) vs grouped
                      (sort by expert, one matmul per expert block)
  * ``soft_sdpa``     causal SDPA vs the hand-written masked softmax path
                      for the second-stage selection inside Scaffold
  * ``sample_diag``   full routing audit every step vs audit only on log steps
                      (the non-log steps then take the plain top-k routing)

Modes
  check        forward logits and full-parameter gradients across all eight
               combinations, at gate=0 and at gate=0.3 (payloads receiving
               gradient).
  finiteness   float64 central-difference directional derivative vs the
               analytic gradient, which covers every parameter at once.
  time         2 x 2 x 2 training ablation: same batches, same seeds, same
               step budget; reports validation cross entropy (the language
               model's own error metric) and measured wall-clock seconds.
  attrib       capacity-conserving points separating "fewer candidate experts"
               from "the freed capacity went to the shared layer".
"""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from train_v3 import load_data
from train_v8 import build_v8
from training_contract import cosine_with_warmup
from composable_expert import ComposableExpert

DATA = "data_25mb.txt"
SEQ, BS = 32, 2
BASE = dict(d=64, n=32, L=1, h=16, n_cells=1, seq_len=SEQ, rank=4, temp=5.0,
            n_head=4, scaffold_top_k=32, select_mode="soft", shared_mult=4,
            h_cell=8, k=4, chunk=1, mem_budget=256, context_mode="direct")

COMBOS = [(dp, sd, dg) for dp in ("gather", "grouped")
          for sd in (False, True) for dg in (False, True)]


def build(seed, vocab, dispatch="gather", sdpa=False, **over):
    """Identical initialisation for every switch setting (seed pinned first)."""
    kw = dict(BASE)
    kw.update(over)
    a = SimpleNamespace(seed=seed, soft_sdpa=sdpa, dispatch=dispatch, **kw)
    torch.manual_seed(seed)
    return build_v8(a, vocab, "cpu")


def count(model):
    return sum(p.numel() for p in model.parameters())


def scores(model, x):
    out = model(x)
    return out[0] if isinstance(out, tuple) else out


def ce(model, x, y):
    return F.cross_entropy(scores(model, x).flatten(0, 1), y.flatten())


def payloads(model):
    return [c for layer in model.layers for c in layer
            if isinstance(c, ComposableExpert)]


def set_gate(model, value):
    with torch.no_grad():
        for c in payloads(model):
            c.gate.fill_(value)


def one_pass(model, x, xv, y):
    model.eval()
    for p in model.parameters():
        p.grad = None
    with torch.no_grad():
        logits = scores(model, xv).detach().clone()
    loss = ce(model, x, y)
    loss.backward()
    g = {k: p.grad.detach().clone() for k, p in model.named_parameters()
         if p.grad is not None}
    return float(loss.item()), logits, g


# ---------------------------------------------------------------- check
def check(vocab, seed=0):
    x, y = FIXED_TRAIN[0]
    xv, _ = FIXED_VAL[0]
    closed, opened = [], []
    ref_c = ref_o = None
    for dispatch, sdpa, diag in COMBOS:
        # gate = 0: only the shared path carries gradient
        model = build(seed, vocab, dispatch, sdpa)
        for c in payloads(model):
            c.sample_diagnostics = diag
        loss, logits, g = one_pass(model, x, xv, y)
        if ref_c is None:
            ref_c = (logits, g)
        closed.append(dict(
            dispatch=dispatch, soft_sdpa=sdpa, sample_diag=diag,
            loss=loss,
            max_abs_dlogit=(logits - ref_c[0]).abs().max().item(),
            max_abs_dgrad=max((g[k] - ref_c[1][k]).abs().max().item() for k in g),
            n_params=count(model),
            flops_per_token=payloads(model)[0].flops_per_token()))

        # gate = 0.3: every payload receives gradient
        set_gate(model, 0.3)
        loss_o, logits_o, g_o = one_pass(model, x, xv, y)
        if ref_o is None:
            ref_o = (logits_o, g_o)
        opened.append(dict(
            dispatch=dispatch, soft_sdpa=sdpa, sample_diag=diag,
            loss=loss_o,
            max_abs_dlogit=(logits_o - ref_o[0]).abs().max().item(),
            max_abs_dgrad=max((g_o[k] - ref_o[1][k]).abs().max().item() for k in g_o),
            grad_scale=max(g_o[k].abs().max().item() for k in g_o),
            max_abs_dgrad_E1=(g_o["layers.0.0.E1"] - ref_o[1]["layers.0.0.E1"])
            .abs().max().item()))
    return dict(seed=seed, closed_gate=closed, open_gate=opened,
                params=closed[0]["n_params"])


# --------------------------------------------------- finite differences
def direction_test(seed=0, directions=4, eps=1e-6):
    """Central-difference directional derivative vs the analytic gradient."""
    torch.manual_seed(seed)
    d, n, h, hc, k, T = 16, 6, 8, 4, 2, 8
    cell = ComposableExpert(d, n, h=h, h_cell=hc, k=k, seq_len=T,
                            chunk_size=1).double()
    with torch.no_grad():
        cell.gate.fill_(0.4)
    x = torch.randn(2 * T, d, dtype=torch.float64, requires_grad=True)
    w = torch.randn(d, dtype=torch.float64)

    def loss_fn():
        out, _ = cell(x)
        return (out @ w).sum()

    params = [p for p in cell.parameters() if p.requires_grad]
    loss_fn().backward()
    analytic = [p.grad.detach().clone() for p in params]
    rows = []
    with torch.no_grad():
        for r in range(directions):
            g = torch.Generator().manual_seed(1000 + r)
            vs = [torch.randn(p.shape, generator=g, dtype=torch.float64)
                  for p in params]
            for p, v in zip(params, vs):
                p.add_(v, alpha=eps)
            lp = float(loss_fn())
            for p, v in zip(params, vs):
                p.add_(v, alpha=-2 * eps)
            lm = float(loss_fn())
            for p, v in zip(params, vs):
                p.add_(v, alpha=eps)
            numeric = (lp - lm) / (2 * eps)
            exact = sum(float((a * v).sum()) for a, v in zip(analytic, vs))
            rows.append(dict(direction=r, numeric=numeric, analytic=exact,
                             abs_diff=abs(numeric - exact),
                             rel_diff=abs(numeric - exact)
                             / max(abs(exact), 1e-12)))
    return dict(eps=eps, shape=dict(d=d, n=n, h=h, h_cell=hc, k=k, seq_len=T),
                rows=rows,
                note="payload payloads use only the top-k rows of E1/E2; the "
                     "test is a full-parameter directional derivative, not a "
                     "per-entry gradcheck")


# ---------------------------------------------------------------- time
def run_training(model, batches, validation, steps, diag_on_demand):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .95))
    cells = payloads(model)
    curve = []
    start = time.perf_counter()
    for i, (x, y) in enumerate(batches[:steps]):
        model.train()
        for c in cells:
            c.sample_diagnostics = (i % 10 == 0) if diag_on_demand else True
        opt.param_groups[0]["lr"] = cosine_with_warmup(i, steps, 3e-4, 100)
        opt.zero_grad(set_to_none=True)
        ce(model, x, y).backward()
        opt.step()
        if (i + 1) % 100 == 0 or i + 1 == steps:
            model.eval()
            with torch.no_grad():
                loss = torch.stack([ce(model, *b) for b in validation]).mean().item()
            curve.append(dict(step=i + 1, seconds=time.perf_counter() - start,
                              loss=loss))
    return curve


def time_ablation(vocab, seeds, steps, out):
    rows = []
    for seed in range(seeds):
        torch.manual_seed(130000 + seed)
        batches = [GET("train") for _ in range(steps)]
        rotation = seed % len(COMBOS)
        for dispatch, sdpa, diag in COMBOS[rotation:] + COMBOS[:rotation]:
            model = build(seed, vocab, dispatch, sdpa)
            curve = run_training(model, batches, FIXED_VAL, steps, diag)
            row = dict(seed=seed, dispatch=dispatch, soft_sdpa=sdpa,
                       sample_diag_on_demand=diag, params=count(model),
                       curve=curve, val_loss=curve[-1]["loss"],
                       seconds=curve[-1]["seconds"])
            rows.append(row)
            out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print("  %-7s sdpa=%d diag_on_demand=%d seed=%d  loss=%.5f  %.2fs"
                  % (dispatch, sdpa, diag, seed, row["val_loss"],
                     row["seconds"]), flush=True)
    return rows


# -------------------------------------------------------------- attrib
POINTS = [
    ("base_n32_hcell8_h16", dict(n=32, k=4, h_cell=8, h=16)),
    ("n8_hcell32_h16", dict(n=8, k=2, h_cell=32, h=16)),
    ("n8_hcell8_h208", dict(n=8, k=2, h_cell=8, h=208)),
    ("n8_hcell16_h144", dict(n=8, k=2, h_cell=16, h=144)),
    ("n8_hcell8_h16", dict(n=8, k=2, h_cell=8, h=16)),
]


def attrib(vocab, seeds, steps, out):
    rows = []
    for seed in range(seeds):
        torch.manual_seed(130000 + seed)
        batches = [GET("train") for _ in range(steps)]
        rotation = seed % len(POINTS)
        for name, over in POINTS[rotation:] + POINTS[:rotation]:
            model = build(seed, vocab, "gather", False, **over)
            curve = run_training(model, batches, FIXED_VAL, steps, True)
            row = dict(seed=seed, point=name, over=over, params=count(model),
                       composed_width=payloads(model)[0].k
                       * payloads(model)[0].h_cell
                       + payloads(model)[0].h,
                       val_loss=curve[-1]["loss"], seconds=curve[-1]["seconds"],
                       curve=curve)
            rows.append(row)
            out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print("  %-20s seed=%d  params=%d  loss=%.5f  %.2fs"
                  % (name, seed, row["params"], row["val_loss"],
                     row["seconds"]), flush=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", nargs="+", default=["all"],
                   choices=["check", "finiteness", "time", "attrib", "all"])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--out", type=Path, default=Path("."))
    args = p.parse_args()
    torch.set_num_threads(1)
    GET, VOCAB = load_data(DATA, SEQ, BS)
    torch.manual_seed(120000)
    FIXED_VAL = [GET("val") for _ in range(20)]
    torch.manual_seed(130000)
    FIXED_TRAIN = [GET("train") for _ in range(max(args.steps, 1))]
    modes = (["check", "finiteness", "time", "attrib"]
             if "all" in args.mode else args.mode)
    if "check" in modes:
        res = check(VOCAB)
        (args.out / "switch_check.json").write_text(
            json.dumps(res, indent=2), encoding="utf-8")
        print("check  closed gate: max dlogit %.2e  max dgrad %.2e"
              % (max(r["max_abs_dlogit"] for r in res["closed_gate"]),
                 max(r["max_abs_dgrad"] for r in res["closed_gate"])), flush=True)
        print("check  open gate  : max dlogit %.2e  max dgrad %.2e  (grad scale %.2e)"
              % (max(r["max_abs_dlogit"] for r in res["open_gate"]),
                 max(r["max_abs_dgrad"] for r in res["open_gate"]),
                 res["open_gate"][0]["grad_scale"]), flush=True)
    if "finiteness" in modes:
        res = direction_test()
        (args.out / "switch_finiteness.json").write_text(
            json.dumps(res, indent=2), encoding="utf-8")
        print("finiteness: max rel diff %.2e"
              % max(r["rel_diff"] for r in res["rows"]), flush=True)
    if "time" in modes:
        time_ablation(VOCAB, args.seeds, args.steps, args.out / "switch_time.json")
    if "attrib" in modes:
        attrib(VOCAB, args.seeds, args.steps, args.out / "switch_attrib.json")
