"""Budget-matched paired routing and composition experiments on the local corpus."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from speed_experiment import ce, count, make, scores
from train_v3 import load_data
from train_v8 import build_optimizer, grad_norm_split, gram_eff_rank, purity_stats
from training_contract import cosine_with_warmup


class MatchedHead(nn.Module):
    """Use the control's 32 extra coefficients as trainable output channel gains."""
    def __init__(self, head):
        super().__init__()
        self.head = head
        self.gain = nn.Parameter(torch.ones(32))

    def forward(self, x):
        return self.head(x) * self.gain.repeat(2)


def configure(kind, seed, vocab):
    model = make("v8", seed, vocab)
    cell = model.layers[0][0]
    if kind == "control":
        cell.head = MatchedHead(cell.head)
    else:
        cell.gate = nn.Parameter(cell.gate.detach().expand(cell.n).clone())
        cell.gate_mode, cell.per_expert_gate = "per_expert", True
        cell.log_tau = nn.Parameter(torch.zeros(1))
        cell.tau_learnable = cell.router_temp_anneal = True
        cell.composition = dict(p0="parallel", cross="cross", regularized="parallel",
                                tandem="tandem", combined="cross_tandem")[kind]
        if kind in ("regularized", "combined"):
            cell.balance_weight, cell.orthogonal_weight = .01, .01
    return model, cell


def train(kind, seed, vocab, batches, validation):
    model, cell = configure(kind, seed, vocab)
    opt, _ = build_optimizer(model, .0003, (.9, .95), 1 if kind == "control" else 2)
    history = []
    model.eval()
    with torch.no_grad():
        x = validation[0][0]
        changed = x.clone()
        changed[:, 16:] = (x[:, 16:] + 1) % vocab
        torch.testing.assert_close(scores(model, x)[:, :16], scores(model, changed)[:, :16], rtol=0, atol=0)
    start = time.perf_counter()
    for i, batch in enumerate(batches):
        model.train()
        cell.set_tau_progress(i / max(1, len(batches)-1))
        cell.sample_diagnostics = False
        for group in opt.param_groups:
            group["lr"] = group.get("_scale", 1.) * cosine_with_warmup(i, len(batches), .0003, 100)
        opt.zero_grad(set_to_none=True)
        objective = ce(model, *batch)
        if cell.regularization is not None:
            objective = objective + cell.regularization
        objective.backward()
        opt.step()
        if (i+1) in (100, 300, 1000, 2000, len(batches)):
            model.eval()
            cell.sample_diagnostics = True
            with torch.no_grad():
                losses, purities = [], []
                for val_batch in validation:
                    losses.append(ce(model, *val_batch))
                    purities.append(purity_stats(model))
                p_full, p_selected = torch.tensor(purities).mean(0).tolist()
                loss = torch.stack(losses).mean().item()
            history.append(dict(step=i+1, loss=loss, seconds=time.perf_counter()-start,
                                purity=p_full, selected_purity=p_selected,
                                rank90=gram_eff_rank(cell)[0], grad_ratio=grad_norm_split(model)[2],
                                tau=float(torch.as_tensor(cell.current_tau()).detach())))
    with torch.no_grad():
        gate = cell.gate.clone()
        cell.gate.zero_()
        ablated = torch.stack([ce(model, *b) for b in validation]).mean().item()
        cell.gate.copy_(gate)
    return dict(seed=seed, kind=kind, params=count(model), history=history,
                loss_without_experts=ablated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--kinds", nargs="+", default=["control", "p0", "combined"],
                        choices=["control","p0","cross","regularized","tandem","combined"])
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(1)
    get, vocab = load_data("data_25mb.txt", 32, 2)
    torch.manual_seed(120000)
    validation = [get("val") for _ in range(20)]
    rows = []
    for seed in range(a.seeds):
        torch.manual_seed(130000+seed)
        batches = [get("train") for _ in range(a.steps)]
        cut = seed % len(a.kinds)
        for kind in a.kinds[cut:]+a.kinds[:cut]:
            row = train(kind, seed, vocab, batches, validation)
            rows.append(row)
            assert len({r["params"] for r in rows}) == 1
            a.out.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
            print(seed, kind, row["history"][-1], flush=True)
