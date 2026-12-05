# -*- coding: utf-8 -*-
"""v8 训练脚本：真·拼专家。

与 train_v4.py 完全同源（复用 load_data / evaluate / leak_check），
唯一区别是把细胞器换成 ComposableExpert。
数据管线、评估口径、H2 判据全部不变，保证与 v3/v4 可直接对比。

新增参数：
  --k        每个 chunk 自主选出几个忆点来拼（拼装粒度）
  --h-cell   每个忆点的独立隐层宽度（拼后等效宽度 = k × h_cell）
  --chunk    几个 token 共用一组专家（显存安全阀，见下）

显存说明（重要）：
  E1[topi] 的形状是 [C, k, d, h_cell]，C 是 chunk 数。
  chunk=1 时 C=B*T，会炸显存；chunk=32 时 C=B*T/32，可控。
  因果语言模型默认 chunk=1。chunk>1 会让块开头的 token 看到同块后文。
"""
import argparse
import hashlib
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from train_v3 import load_data, evaluate, configure_runtime, resolve_device
from scaffold_v3 import leak_check
from snowflake_v4 import SnowflakeLMV4
from composable_expert import ComposableExpert
from training_contract import comparison_contract, cosine_with_warmup


def build_v8(a, vocab_size, device):
    """先按 v4 搭好骨架（含核架/嵌入/位置/norm），再把细胞器换成真拼专家。"""
    model = SnowflakeLMV4(
        vocab_size=vocab_size, d=a.d, n=a.n, L=a.L, h=a.h,
        n_cells=a.n_cells, seq_len=a.seq_len, rank=a.rank, temp=a.temp,
        n_head=a.n_head, scaffold_top_k=a.scaffold_top_k,
        select_mode=a.select_mode,
        variant="base",          # 共享基底已内置在 ComposableExpert，不再外接
        shared_mult=a.shared_mult, seed=a.seed,
    ).to(device)

    for li in range(a.L):
        for ci in range(a.n_cells):
            model.layers[li][ci] = ComposableExpert(
                d=a.d, n_organelles=a.n, h=a.h,
                h_cell=a.h_cell, k=a.k,
                seq_len=a.seq_len, chunk_size=a.chunk,
                temp=a.temp, hinge_mode="loss",
                use_hinge_low=False, log_sharp=True,
                min_eff_organs=0,
                seed=a.seed * 1000 + li * 10 + ci,
                mem_budget_mb=a.mem_budget,
                context_mode=a.context_mode,
                # 修正开关（缺省即旧行为，故旧脚本无需改动）
                gate_mode=getattr(a, "gate_mode", "shared"),
                gate_init=getattr(a, "gate_init", 0.0),
                router_temp_anneal=getattr(a, "router_temp_anneal", False),
                tau_init=getattr(a, "tau_init", 2.0),
                tau_final=getattr(a, "tau_final", 0.5),
                tau_schedule=getattr(a, "tau_schedule", "linear"),
                tau_learnable=getattr(a, "tau_learnable", False),
            ).to(device)
            model.layers[li][ci].dispatch = getattr(a, "dispatch", "gather")
            model.layers[li][ci].composition = getattr(a, "composition", "parallel")
            model.layers[li][ci].balance_weight = getattr(a, "balance_weight", 0.)
            model.layers[li][ci].orthogonal_weight = getattr(a, "orthogonal_weight", 0.)
        model.scaffolds[li].soft_sdpa = getattr(a, "soft_sdpa", False)
    return model


def _cells(model):
    """展平所有细胞（拼专家实例）。"""
    out = []
    for layer in model.layers:
        for cell in layer:
            out.append(cell)
    return out


def _is_expert_param(name):
    """专家载荷参数：E1 / E2（每忆点的输入/输出映射）。"""
    return name.endswith(".E1") or name.endswith(".E2")


def grad_norm_split(model):
    """诊断 ③：‖∇expert‖ 与 ‖∇shared‖，返回 (expert, shared, ratio)。

    expert = E1/E2 载荷；shared = 共享基底 / 路由 key / 嵌入 / 核架 / head / gate。
    """
    e2 = 0.0
    s2 = 0.0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        v = float(g.pow(2).sum())
        if _is_expert_param(name):
            e2 += v
        else:
            s2 += v
    e, s = math.sqrt(e2), math.sqrt(s2)
    return e, s, (e / s if s > 0 else float("inf"))


def gram_eff_rank(cell, energy=0.90):
    """诊断 ②：专家权重 Gram 的有效秩（主成分累计能量达 energy 所需维数）。

    做法：把第 i 个专家的 E1_i[d,h] 与 E2_i[h,d] 展平成向量，堆成 X[n, p]，
    求 Gram = X Xᵀ [n, n]，取特征值降序累计能量首次 ≥ energy 的维数 m。
    返回 (m, m/n, 首成分能量占比)。另给出「去均值」版本 m_c（去掉公共方向后
    还剩多少个独立专家方向），用于区分“只是共享均值方向”与“真分化”。
    """
    with torch.no_grad():
        X = torch.cat([cell.E1.reshape(cell.n, -1),
                       cell.E2.reshape(cell.n, -1)], dim=1).double()

        def _rank(M):
            G = M @ M.T
            ev = torch.linalg.eigvalsh(G).clamp_min(0.0).flip(0)
            tot = ev.sum().clamp_min(1e-12)
            cum = torch.cumsum(ev, 0) / tot
            m = int((cum < energy).sum().item()) + 1
            m = max(1, min(m, cell.n))
            return m, float(ev[0] / tot)

        m_raw, top_share = _rank(X)
        m_cen, _ = _rank(X - X.mean(0, keepdim=True))
    return m_raw, m_raw / float(cell.n), m_cen, top_share


def purity_stats(model):
    """诊断 ①：路由纯度 P = mean_tokens(Σ_i w_i²)。

    需要在 forward 时开了 sample_diagnostics 才有 cell._last_mix。
    返回 (purity_full, purity_topk)；purity_full 与 eff_organs 互为倒数。
    """
    full, topk = [], []
    for cell in _cells(model):
        w = getattr(cell, "_last_mix", None)
        if w is None:
            continue
        wd = w.detach().float()
        full.append(float((wd * wd).sum(-1).mean()))
        tk, _ = wd.topk(min(cell.k, wd.shape[-1]), dim=-1)
        tk = tk / tk.sum(-1, keepdim=True).clamp_min(1e-9)
        topk.append(float((tk * tk).sum(-1).mean()))
    if not full:
        return None, None
    return sum(full) / len(full), sum(topk) / len(topk)


def init_fingerprint(model):
    """同起点审计：只对公共参数（排除新增的 gate/log_tau）求指纹。"""
    md = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if name.endswith(".gate") or name.endswith(".log_tau"):
            continue
        md.update(name.encode("utf-8"))
        md.update(p.detach().cpu().contiguous().numpy().tobytes())
    return md.hexdigest()[:16]


def build_optimizer(model, base_lr, betas, expert_lr_scale=1.0,
                    expert_lr=0.0, weight_decay=0.01):
    """修正项 3：专家分组学习率。

    expert_lr_scale == 1.0 且 expert_lr <= 0 → 退化为旧的单一 param_group。
    否则建两个 group：专家载荷用独立 lr（= expert_lr 或 base_lr×scale），
    主干（共享基底/路由/嵌入/核架/head/gate）保持 base_lr。
    """
    use_groups = (expert_lr_scale != 1.0) or (expert_lr > 0)
    if not use_groups:
        return torch.optim.AdamW(model.parameters(), lr=base_lr,
                                 weight_decay=weight_decay, betas=betas), None
    g_exp, g_rest = [], []
    for name, p in model.named_parameters():
        (g_exp if _is_expert_param(name) else g_rest).append(p)
    target = expert_lr if expert_lr > 0 else base_lr * expert_lr_scale
    groups = [
        {"params": g_rest, "lr": base_lr, "_scale": 1.0},
        {"params": g_exp, "lr": target,
         "_scale": (target / base_lr if base_lr else 1.0)},
    ]
    opt = torch.optim.AdamW(groups, lr=base_lr,
                            weight_decay=weight_decay, betas=betas)
    info = {"base_lr": base_lr, "expert_lr": target,
            "expert_lr_scale": (target / base_lr if base_lr else 1.0),
            "n_expert_params": sum(p.numel() for p in g_exp),
            "n_trunk_params": sum(p.numel() for p in g_rest)}
    return opt, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n", type=int, default=384)          # 忆点总数
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--h", type=int, default=32)           # 共享基底宽度
    ap.add_argument("--h-cell", type=int, default=32)      # 每忆点隐层宽度
    ap.add_argument("--k", type=int, default=8)            # 拼几个
    ap.add_argument("--chunk", type=int, default=1,
                    help="每 token 独立路由；大于 1 会改变任务定义，只用于速度消融")
    ap.add_argument("--mem-budget", type=float, default=256.0,
                        help="拼装显存预算(MB)，超出自动切逐slot；"
                             "想让每token独立选专家(chunk=1)时它会自动生效")
    ap.add_argument("--context-mode", choices=["direct", "connected"],
                    default="direct",
                    help="direct 跳过每步 N² 器官图；connected 仅作旧机制消融")
    ap.add_argument("--n-cells", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--rank", type=int, default=4)         # 新版不用，留着兼容
    ap.add_argument("--temp", type=float, default=5.0)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--scaffold-top-k", type=int, default=32)
    ap.add_argument("--select-mode", default="soft", choices=["topk", "soft", "none"])
    ap.add_argument("--shared-mult", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--clip-grad-norm", type=float, default=0.0,
                    help="0 表示关闭；仅在所有比较组同时启用时使用")
    ap.add_argument("--aux-loss", action="store_true",
                    help="启用连接图正则；公平主实验默认关闭")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--outdir", default="output/v8")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--fix-mojibake", action="store_true")
    ap.add_argument("--no-leak-check", action="store_true")
    ap.add_argument("--save-ckpt", default=None)
    ap.add_argument("--dispatch", choices=["gather", "grouped"], default="gather")
    ap.add_argument("--composition", choices=["parallel", "cross", "tandem", "cross_tandem"], default="parallel")
    ap.add_argument("--balance-weight", type=float, default=0.)
    ap.add_argument("--orthogonal-weight", type=float, default=0.)
    ap.add_argument("--soft-sdpa", action=argparse.BooleanOptionalAction, default=None,
                    help="use causal SDPA for soft selection (default on CUDA)")
    ap.add_argument("--sample-diagnostics", action="store_true",
                    help="record routing audits and update their EMAs only at log steps")
    # ================= 修正实验开关（全部默认关闭 ⇒ 旧行为）=================
    fg = ap.add_argument_group("fix-1 per-expert gate")
    fg.add_argument("--gate-mode", choices=["shared", "per_expert"],
                    default="shared",
                    help="shared=旧的单一共享标量门(默认)；per_expert=每个忆点独立门向量")
    fg.add_argument("--gate-init", type=float, default=0.0,
                    help="per_expert 模式下各门初值（0=严格恒等起点）")

    ft = ap.add_argument_group("fix-2 router temperature")
    ft.add_argument("--router-temp-anneal", action="store_true",
                    help="开启路由温度退火：logits 先除以 τ，τ 按进度从 tau-init 到 tau-final")
    ft.add_argument("--tau-init", type=float, default=2.0)
    ft.add_argument("--tau-final", type=float, default=0.5)
    ft.add_argument("--tau-schedule", choices=["linear", "exp"], default="linear")
    ft.add_argument("--tau-learnable", action="store_true",
                    help="温度可学习：τ_eff = 退火基准 × exp(log_tau)，log_tau 初值 0")

    fl = ap.add_argument_group("fix-3 grouped expert lr")
    fl.add_argument("--expert-lr-scale", type=float, default=1.0,
                    help="专家载荷 lr 相对主干的倍数（1.0=关闭分组，走旧单 group）")
    fl.add_argument("--expert-lr", type=float, default=0.0,
                    help="专家载荷的绝对 lr（>0 时覆盖 --expert-lr-scale 推出的值）")

    fd = ap.add_argument_group("diagnostics")
    fd.add_argument("--diag-every", type=int, default=10,
                    help="每多少步记录一次三项诊断指标（0=关闭）")
    fd.add_argument("--paired-data", action="store_true",
                    help="用 (batch-seed, step) 派生每步数据，保证不同配置拿到完全相同的 batch")
    fd.add_argument("--batch-seed", type=int, default=700001)
    fd.add_argument("--load-init", default=None,
                    help="载入统一初始 checkpoint（strict=False，仅允许 gate/log_tau 差异）")
    fd.add_argument("--save-init", default=None)
    fd.add_argument("--cpu-threads", type=int, default=0)
    a = ap.parse_args()
    if a.composition != "parallel" and a.dispatch == "grouped":
        ap.error("cross and tandem composition require ordered slots; select gather")
    if min(a.balance_weight, a.orthogonal_weight) < 0:
        ap.error("regularization weights must be nonnegative")

    device_obj = resolve_device("auto")
    configure_runtime(device_obj, a.seed, cpu_threads=a.cpu_threads)
    device = str(device_obj)
    if a.soft_sdpa is None:
        a.soft_sdpa = device_obj.type == "cuda"
    bf16 = device_obj.type == "cuda" and not a.no_bf16 and torch.cuda.is_bf16_supported()
    max_steps = a.max_steps
    tag = a.tag or ("v8_k%d_hc%d_s%d" % (a.k, a.h_cell, a.seed))

    print("=" * 70)
    print("  Snowflake v8 真·拼专家   tag=%s" % tag)
    print("  device=%s  bf16=%s  steps=%d" % (device, bf16, max_steps))
    print("  d=%d  n=%d  L=%d  h_base=%d  h_cell=%d  k=%d  chunk=%d"
          % (a.d, a.n, a.L, a.h, a.h_cell, a.k, a.chunk))
    print("  拼后等效隐层宽度 = k × h_cell + h_base = %d"
          % (a.k * a.h_cell + a.h))
    print("=" * 70, flush=True)

    get_batch, vocab_size = load_data(a.data, a.seq_len, a.bs, a.fix_mojibake)
    model = build_v8(a, vocab_size, device)
    params = sum(p.numel() for p in model.parameters())
    print("[model] 参数量 %s" % format(params, ","), flush=True)

    if vocab_size == 0:
        raise RuntimeError("vocab=0 —— 数据是空的，别往下跑")

    # ---------------- 同起点保障：统一初始 checkpoint ----------------
    init_fp = init_fingerprint(model)
    if a.save_init:
        os.makedirs(os.path.dirname(os.path.abspath(a.save_init)),
                    exist_ok=True)
        torch.save(model.state_dict(), a.save_init)
        print("[init] 已保存统一初始权重 %s  fp=%s" % (a.save_init, init_fp),
              flush=True)
    if a.load_init:
        sd = torch.load(a.load_init, map_location=device, weights_only=True)
        # gate 的形状随 gate_mode 变（[1] 或 [n]），log_tau 只在可学习时存在，
        # 这两类键一律由本配置自行初始化，不进 strict 校验。
        _skip = [k for k in sd if k.endswith(".gate") or k.endswith(".log_tau")]
        sd = {k: v for k, v in sd.items() if k not in _skip}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        bad = [k for k in list(missing) + list(unexpected)
               if not (k.endswith(".gate") or k.endswith(".log_tau"))]
        if bad:
            raise RuntimeError("初始 checkpoint 与模型结构不匹配: %s" % bad)
        init_fp = init_fingerprint(model)
        print("[init] 载入统一初始权重 %s  fp=%s  (本配置自建的键: %d 个)"
              % (a.load_init, init_fp, len(_skip)), flush=True)

    if not a.no_leak_check:
        print("\n[check] 因果泄漏自检 ...", flush=True)
        ok = leak_check(model, vocab_size=vocab_size,
                        seq_len=a.seq_len, B=2, device=device)
        if not ok:
            print("有泄漏，终止。")
            return

    betas = (0.9, 0.95)
    opt, lr_group_info = build_optimizer(
        model, a.lr, betas,
        expert_lr_scale=a.expert_lr_scale, expert_lr=a.expert_lr)
    if lr_group_info:
        print("[fix-3] 专家分组 lr: expert=%s trunk=%s  (专家参数 %s / 主干 %s)"
              % (format(lr_group_info["expert_lr"], ".2e"),
                 format(lr_group_info["base_lr"], ".2e"),
                 format(lr_group_info["n_expert_params"], ","),
                 format(lr_group_info["n_trunk_params"], ",")), flush=True)
    else:
        print("[fix-3] 关闭（单一 param_group，等价旧实现）", flush=True)
    print("[fix-1] gate_mode=%s (门参数 %d 个)" % (a.gate_mode,
          sum(int(c.gate.numel()) for c in _cells(model))), flush=True)
    print("[fix-2] temp_anneal=%s tau %s→%s schedule=%s learnable=%s"
          % (a.router_temp_anneal, a.tau_init, a.tau_final,
             a.tau_schedule, a.tau_learnable), flush=True)

    model.train()
    t0 = time.time()
    hist = []
    diag_hist = []
    start_loss, final_loss = None, None

    for step in range(max_steps):
        lr = cosine_with_warmup(step, max_steps, a.lr, a.warmup_steps)
        for g in opt.param_groups:
            g["lr"] = lr * g.get("_scale", 1.0)

        # 修正项 2：把退火进度广播给每个细胞（τ 已在 forward 内生效）
        if a.router_temp_anneal:
            frac = step / max(1, max_steps - 1)
            for cell in _cells(model):
                cell.set_tau_progress(frac)

        logging_step = step % 10 == 0 or step == max_steps - 1
        diag_step = (a.diag_every > 0 and
                     (step % a.diag_every == 0 or step == max_steps - 1))
        if a.sample_diagnostics or diag_step:
            for layer in model.layers:
                for cell in layer:
                    cell.sample_diagnostics = logging_step or diag_step
        # 配对数据：同一 (batch_seed, step) ⇒ 所有配置拿到逐元素相同的 batch
        if a.paired_data:
            torch.manual_seed(a.batch_seed * 1000003 + step)
        x, y = get_batch("train")
        x, y = x.to(device), y.to(device)

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits, diag = model(x)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                               y.view(-1))

        hs = model.heal_sum()
        for cell in _cells(model):
            if cell.regularization is not None:
                loss = loss + cell.regularization
        if a.aux_loss and hs is not None:
            loss = loss + hs

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip_grad_norm)
        # 诊断 ③：梯度标度比（在 opt.step 之前采样，反映本步真实梯度）
        g_exp = g_sh = g_ratio = None
        if diag_step:
            g_exp, g_sh, g_ratio = grad_norm_split(model)
        opt.step()

        if diag_step:
            p_full, p_topk = purity_stats(model)
            _cells_all = _cells(model)
            ref = _cells_all[0]
            m_raw, m_ratio, m_cen, top_share = gram_eff_rank(ref)
            taus = [float(torch.as_tensor(c.current_tau()).detach()) for c in _cells_all]
            gates = torch.cat([c.gate.detach().reshape(-1).float()
                               for c in _cells_all])
            diag_hist.append({
                "step": step,
                "loss": float(loss.item()),
                "purity_full": p_full,
                "purity_topk": p_topk,
                "eff_organs_from_purity": (1.0 / p_full if p_full else None),
                "gram_rank": m_raw, "gram_rank_ratio": m_ratio,
                "gram_rank_centered": m_cen,
                "gram_top_energy_share": top_share,
                "grad_expert": g_exp, "grad_shared": g_sh,
                "grad_ratio": g_ratio,
                "tau_mean": (sum(taus) / len(taus)) if taus else None,
                "gate_mean": float(gates.mean()), "gate_std": float(gates.std(unbiased=False)),
                "gate_min": float(gates.min()), "gate_max": float(gates.max()),
            })

        if logging_step:
            lv = loss.item()
            if start_loss is None:
                start_loss = lv
            final_loss = lv
            eff = diag.get("eff_organs")
            eff_s = "%.1f" % float(eff) if eff is not None else "-"
            vn = diag.get("wiring_var_norm")
            vn_s = "%.4f" % float(vn) if vn is not None else "-"
            gt = diag.get("gate")
            gt_s = "%.4f" % float(gt) if gt is not None else "-"
            print("  step %5d  loss=%.4f  lr=%.2e  eff=%s  var_norm=%s  gate=%s"
                  % (step, lv, lr, eff_s, vn_s, gt_s), flush=True)
            hist.append({"step": step, "loss": lv, "lr": lr,
                         "eff": float(eff) if eff is not None else None,
                         "var_norm": float(vn) if vn is not None else None,
                         "gate": float(gt) if gt is not None else None})

    elapsed = time.time() - t0
    # 配对模式下评估也用固定种子，保证各配置的 val 采样完全一致
    if a.paired_data:
        torch.manual_seed(a.batch_seed * 1000003 + max_steps + 99991)
    val_loss = evaluate(model, get_batch, 20, device, bf16)

    def _last(key):
        for h in reversed(hist):
            if h.get(key) is not None:
                return h[key]
        return None

    eff_last = _last("eff")
    vn_last = _last("var_norm")
    gt_last = _last("gate")
    h2 = "pass" if (vn_last is not None and vn_last > 0.05) else \
         ("n/a" if vn_last is None else "fail")

    os.makedirs(a.outdir, exist_ok=True)

    def _diag_mean(key, last_k=10):
        vals = [d[key] for d in diag_hist[-last_k:] if d.get(key) is not None]
        return (sum(vals) / len(vals)) if vals else None

    def _diag_last(key):
        for d in reversed(diag_hist):
            if d.get(key) is not None:
                return d[key]
        return None

    diag_summary = {
        "purity_full_last": _diag_last("purity_full"),
        "purity_topk_last": _diag_last("purity_topk"),
        "purity_full_tail10": _diag_mean("purity_full"),
        "purity_topk_tail10": _diag_mean("purity_topk"),
        "gram_rank_last": _diag_last("gram_rank"),
        "gram_rank_ratio_last": _diag_last("gram_rank_ratio"),
        "gram_rank_centered_last": _diag_last("gram_rank_centered"),
        "gram_rank_tail10": _diag_mean("gram_rank"),
        "grad_ratio_last": _diag_last("grad_ratio"),
        "grad_ratio_tail10": _diag_mean("grad_ratio"),
        "tau_last": _diag_last("tau_mean"),
        "gate_std_last": _diag_last("gate_std"),
        "gate_mean_last": _diag_last("gate_mean"),
        "gram_top_energy_share_last": _diag_last("gram_top_energy_share"),
        "n_points": len(diag_hist),
    }

    print("\n" + "=" * 70)
    print("  [%s] 完成" % tag)
    print("    起始 loss = %.4f" % start_loss)
    print("    末步 loss = %.4f" % final_loss)
    print("    val  loss = %.4f   ppl = %.4f" % (val_loss, math.exp(val_loss)))
    print("    eff_organs(末) = %s" % eff_last)
    print("    var_norm(末)   = %s   -> H2 %s  (阈值 0.05)" % (vn_last, h2))
    print("    gate(末)       = %s   <- 若仍≈0，说明模型没启用拼装" % gt_last)
    print("    purity(全) = %s   purity(topk) = %s"
          % (diag_summary["purity_full_last"], diag_summary["purity_topk_last"]))
    print("    gram 有效秩 = %s  (去均值 %s)  首成分能量占比 = %s"
          % (diag_summary["gram_rank_last"],
             diag_summary["gram_rank_centered_last"],
             diag_summary["gram_top_energy_share_last"]))
    print("    grad 比 ||d_exp||/||d_shared|| = %s   tau = %s"
          % (diag_summary["grad_ratio_last"], diag_summary["tau_last"]))
    print("    参数量 = %s   用时 = %.1fs (%.2f steps/s)"
          % (format(params, ","), elapsed,
             (max_steps / elapsed if elapsed else 0)))
    print("    ln(vocab) = %.4f" % math.log(vocab_size))
    print("=" * 70)

    rec = {
        "tag": tag, "config": vars(a), "vocab_size": vocab_size,
        "params": params, "start_loss": start_loss, "final_loss": final_loss,
        "val_loss": val_loss, "ppl": math.exp(val_loss),
        "eff_organs_last": eff_last, "var_norm_last": vn_last,
        "gate_last": gt_last, "H2": h2, "elapsed_sec": elapsed,
        "max_steps": max_steps, "steps_per_sec": (max_steps / elapsed if elapsed else None),
        "init_fingerprint": init_fp,
        "lr_groups": lr_group_info,
        "fixes": {"gate_mode": a.gate_mode,
                  "router_temp_anneal": a.router_temp_anneal,
                  "expert_lr_scale": (lr_group_info["expert_lr_scale"]
                                      if lr_group_info else 1.0)},
        "diag_summary": diag_summary,
        "diagnostics": diag_hist,
        "composed_width": a.k * a.h_cell + a.h,
        "training_contract": comparison_contract(
            max_steps, a.lr, a.warmup_steps, betas, bf16,
            a.clip_grad_norm, a.aux_loss),
        "history": hist,
    }
    out = os.path.join(a.outdir, "%s.json" % tag)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    print("[saved] %s" % out)

    if a.save_ckpt:
        torch.save({"model": model.state_dict(), "config": vars(a)}, a.save_ckpt)
        print("[ckpt] %s" % a.save_ckpt)


if __name__ == "__main__":
    main()
