"""
真·拼专家（v8）——“核架选谁，忆点载荷，拼出更宽的专家”

============================================================================
                        与旧版（snowflake_B.py）的根本区别
============================================================================

 旧版（先混合参数 → 单个共享非线性）
     U1  = Σᵢ wᵢ · W1_U[i]                     形状永远是 [d, rank]
     hh  = silu( x@W1_base + (x@U1)@W1_V )     只有一个共享 silu，宽 h=32
     out = hh@W2_base + (hh@U2)@W2_V

   ⇒ U1 是 [d,rank] 矩阵，秩 ≤ rank。混合 1 个和混合 384 个，秩都是 4。
     “拼”发生在瓶颈内部 ⇒ 拼 k 个 = 拼 1 个。这就是“32 人挤 4 人道”。

 新版（各自非线性 → 加权求和，等价于隐层拼接）
     hᵢ  = silu( x @ E1ᵢ )        每个忆点独立做一次非线性，宽 h_cell
     out = base(x) + g · Σᵢ wᵢ · ( hᵢ @ E2ᵢ )

   ⇒ 数学恒等式：
        Σᵢ wᵢ σ(xE1ᵢ)E2ᵢ  ≡  [σ(xE1₁), …, σ(xE1_k)] @ vstack(wᵢE2ᵢ)
     即“加权求和” ≡ “把 k 段隐层拼起来再投影”，拼后宽度 = k × h_cell。
     拼 k 个 = k 倍容量，随 k 线性增长。（verify 第①②条有数值证明）

============================================================================
                              三条主张如何兑现
============================================================================
 自主选拼 : wiring 完全沿用内生机制（忆点匹配 + 核架），不引入任何外部路由器。
           不同输入 → 不同忆点被选中 → 拼出不同的专家（verify 第⑥条）。
 真扩容   : 拼后等效隐层宽度 = k × h_cell，随 k 线性增长（verify 第①②条）。
 高效     : 只算 top-k 个专家。每 token FLOPs = 4·k·d·h_cell，
           k=16,h_cell=32 时与 dense 持平，但总容量是 dense 的 24 倍（第⑤条）。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ComposableExpert(nn.Module):
    """drop-in 替代 SnowflakeB：forward(x, perm, force_mix) -> (out, info)"""

    def __init__(self, d, n_organelles=384, h=32, rank=4,
                 h_cell=32, k=8, renorm=True,
                 band=0.5, width=0.1, target_partners=4.0, temp=2.0,
                 seq_len=128, chunk_size=32,
                 hinge_mode="loss", hinge_start=0.8, hinge_coef=1.0,
                 hinge_low=0.3, hinge_low_coef=1.0, use_hinge_low=False,
                 sharp_warn=0.7, log_sharp=False,
                 min_eff_organs=0, seed=0, mem_budget_mb=256.0,
                 context_mode="direct",
                 # ---- 修正项 1：per-expert gate（默认关闭，保持向后兼容）----
                 gate_mode="shared", gate_init=0.0,
                 # ---- 修正项 2：路由温度退火 + 可学习温度（默认关闭）----
                 router_temp_anneal=False, tau_init=2.0, tau_final=0.5,
                 tau_schedule="linear", tau_learnable=False,
                 tau_clip=(0.05, 100.0)):
        super().__init__()
        self.d, self.n, self.h = d, n_organelles, h
        self.rank = rank                    # 仅为兼容旧签名，新版不再限制容量
        self.h_cell, self.k = h_cell, min(k, n_organelles)
        self.renorm = renorm
        self.band, self.width = band, width
        self.target_partners = target_partners
        self.temp = temp
        self.seq_len = seq_len
        self.chunk_size = chunk_size if (chunk_size > 1
                                         and seq_len % chunk_size == 0) else 1
        self.hinge_mode = hinge_mode
        self.hinge_start, self.hinge_coef = hinge_start, hinge_coef
        self.hinge_low, self.hinge_low_coef = hinge_low, hinge_low_coef
        self.use_hinge_low = use_hinge_low
        self.sharp_warn, self.log_sharp = sharp_warn, log_sharp
        self.min_eff_organs = int(min_eff_organs)
        # 显存安全阀：一次性 gather 会形成 [C,k,d,h_cell]。
        # 超预算时自动改逐 slot 计算（峰值降为 1/k），使 chunk=1 也能跑。
        self.mem_budget_mb = float(mem_budget_mb)
        if context_mode not in ("direct", "connected"):
            raise ValueError("context_mode must be 'direct' or 'connected'")
        # ``connected`` is retained for an ablation.  Its dense N x N graph
        # construction is not part of the fast sparse-payload path.
        self.context_mode = context_mode
        self.dispatch = "gather"
        self.composition = "parallel"
        self.balance_weight = 0.
        self.orthogonal_weight = 0.
        self.regularization = None
        self.sample_diagnostics = True

        g = torch.Generator().manual_seed(seed)

        # ---- 忆点（方向载体，沿用红线6的原初始化，尺度不可改）----
        base = torch.randn(d, generator=g)
        base = F.normalize(base, dim=-1) * 0.5 * math.sqrt(d)
        self.organelle_memory = nn.Parameter(
            base + torch.randn(n_organelles, d, generator=g) * 0.5)

        # ---- 共享基底：所有 token 都经过的公共通道（= v4_shared 证明有效的那一层）----
        self.W1_base = nn.Parameter(torch.randn(d, h, generator=g)
                                    * (2.0 / math.sqrt(d)))
        self.W2_base = nn.Parameter(torch.randn(h, d, generator=g)
                                    * (2.0 / math.sqrt(h)))
        self.b2 = nn.Parameter(torch.zeros(d))

        # ---- 忆点载荷：每个忆点一个独立小 FFN（d → h_cell → d）----
        s1 = 1.0 / math.sqrt(d)
        s2 = 1.0 / math.sqrt(h_cell)
        self.E1 = nn.Parameter(torch.randn(n_organelles, d, h_cell,
                                           generator=g) * s1)
        self.E2 = nn.Parameter(torch.randn(n_organelles, h_cell, d,
                                           generator=g) * s2)

        # ---- 零门：起步 g=0 ⇒ 严格恒等；且 E1/E2 随机 ⇒ g 有梯度，不会死锁 ----
        # 修正项 1：把「单个共享标量 gate」换成「每个专家独立 gate」。
        #   gate_mode="shared"     → gate 形状 [1]（旧路径，默认，行为完全不变）
        #   gate_mode="per_expert" → gate 形状 [n]，第 i 个门只缩放第 i 个专家的载荷
        # 语义：out = base(x) + Σ_i (w_i · g_i) · (silu(x E1_i) E2_i)
        if gate_mode not in ("shared", "per_expert"):
            raise ValueError("gate_mode must be 'shared' or 'per_expert'")
        self.gate_mode = gate_mode
        self.per_expert_gate = (gate_mode == "per_expert")
        if self.per_expert_gate:
            self.gate = nn.Parameter(torch.full((n_organelles,),
                                                float(gate_init)))
        else:
            self.gate = nn.Parameter(torch.zeros(1))

        # ---- 修正项 2：路由温度 τ（logits / τ），默认 τ=1 ⇒ 旧行为 ----
        #   router_temp_anneal=False → τ ≡ 1（旧路径）
        #   退火形态：linear τ=τ0+(τ1-τ0)p；exp τ=τ0·(τ1/τ0)^p，p∈[0,1]
        #   tau_learnable=True → 在退火基准上乘 exp(log_tau)，log_tau 初始 0
        if tau_schedule not in ("linear", "exp"):
            raise ValueError("tau_schedule must be 'linear' or 'exp'")
        if min(tau_init, tau_final, tau_clip[0]) <= 0 or tau_clip[0] > tau_clip[1]:
            raise ValueError("temperatures must be positive and clip bounds ordered")
        self.router_temp_anneal = bool(router_temp_anneal)
        self.tau_init, self.tau_final = float(tau_init), float(tau_final)
        self.tau_schedule = tau_schedule
        self.tau_learnable = bool(tau_learnable)
        self.tau_clip = (float(tau_clip[0]), float(tau_clip[1]))
        self._tau_progress = 0.0
        if self.tau_learnable:
            self.log_tau = nn.Parameter(torch.zeros(1))

        self.head = nn.Linear(d, d, bias=False)
        self.register_buffer("mix_ema", torch.ones(n_organelles) / n_organelles)
        self.register_buffer("fitness_ema", torch.ones(n_organelles) / n_organelles)
        self.heal_term = None
        self._diag = {}
        self._last_mix = None

    # ------------------------------------------------------------ 连接
    def connect(self):
        m = F.normalize(self.organelle_memory, dim=-1)
        cos = m @ m.T
        c = torch.exp(-(((cos - self.band) / self.width) ** 2))
        c = c / (c.sum(-1, keepdim=True)
                 + self.target_partners) * self.target_partners
        off = ~torch.eye(self.n, dtype=torch.bool, device=c.device)
        self.heal_term = None
        if self.hinge_mode == "loss":
            ex = (F.relu(cos - self.hinge_start) ** 2) * off.float()
            self.heal_term = ex.sum() * self.hinge_coef / (self.n * (self.n - 1))
            if self.use_hinge_low:
                exl = (F.relu(self.hinge_low - cos) ** 2) * off.float()
                self.heal_term = (self.heal_term
                                  + exl.sum() * self.hinge_low_coef
                                  / (self.n * (self.n - 1)))
        self._cos = cos.detach()
        return c, {
            "in_band": ((cos > self.band - 2 * self.width)
                        & (cos < self.band + 2 * self.width)).float()[off].mean().detach(),
            "cos_mean": cos.detach()[off].mean(),
            "cos_std": cos.detach()[off].std(),
            "connect_rowsum": c.detach().sum(-1).mean(),
        }

    def _chunk_view(self, x):
        N, d = x.shape
        if self.chunk_size <= 1 or N % self.seq_len != 0:
            return x.unsqueeze(1)
        B = N // self.seq_len
        return x.view(B, self.seq_len // self.chunk_size,
                      self.chunk_size, d).reshape(-1, self.chunk_size, d)

    # ------------------------------------------------------------ 温度调度
    def set_tau_progress(self, frac):
        """训练器每个 step 调用一次：frac∈[0,1] 表示退火进度。"""
        frac = float(frac)
        self._tau_progress = 0.0 if frac < 0 else (1.0 if frac > 1 else frac)

    def current_tau(self):
        """当前路由温度。未开退火时恒为 1.0（旧行为）；可学习时返回张量以保梯度。"""
        if not self.router_temp_anneal:
            base = 1.0
        elif self.tau_schedule == "exp":
            base = self.tau_init * (self.tau_final / self.tau_init) \
                ** self._tau_progress
        else:
            base = self.tau_init + (self.tau_final - self.tau_init) \
                * self._tau_progress
        if not self.tau_learnable:
            return base
        lo, hi = self.tau_clip
        return (base * torch.exp(self.log_tau)).clamp(lo, hi)

    # ------------------------------------------------------------ 前向
    def forward(self, x, perm=None, force_mix=None):
        N, d = x.shape
        if self.context_mode == "connected":
            c, cm = self.connect()
            key = self.organelle_memory + c.T @ self.organelle_memory
        else:
            # Avoid an all-pairs organelle graph for every token batch.  The
            # router still scores all keys, but only the selected k payloads
            # are materialised and evaluated below.
            self.heal_term = None
            key = self.organelle_memory
            cm = {"context_mode": "direct"}

        xc = self._chunk_view(x)                      # [C, P, d]
        C, P, _ = xc.shape
        xsum = xc.mean(1)
        logits = xsum @ key.T / math.sqrt(self.d) * self.temp
        # 修正项 2：路由温度。τ=1 时此行等价于旧实现（默认关闭）。
        _tau = self.current_tau()
        if not (isinstance(_tau, float) and _tau == 1.0):
            logits = logits / _tau
        if (self.renorm and not self.sample_diagnostics and
                self.min_eff_organs == 0 and force_mix is None and perm is None):
            values, topi = logits.topk(self.k, dim=-1)
            topw = values.softmax(dim=-1)
        else:
            wiring = logits.softmax(dim=-1)
            if self.min_eff_organs > 0:
                wiring = self.enforce_min_effective(wiring, self.min_eff_organs)
            if force_mix is not None:
                fm = force_mix.unsqueeze(0) if force_mix.dim() == 1 else force_mix
                wiring = fm.to(wiring.dtype).expand(C, -1)
            elif perm is not None:
                wiring = wiring[perm]
            topw, topi = wiring.topk(self.k, dim=-1)
            if self.renorm:
                topw = topw / topw.sum(-1, keepdim=True).clamp_min(1e-9)

        # 修正项 1：门的作用位置。
        #   shared     → mixw = topw · g      （旧路径：先混合再乘标量，完全等价）
        #   per_expert → mixw = topw · g[topi]（每个专家在自己的载荷上单独缩放到 gate）
        if self.per_expert_gate:
            mixw = topw * self.gate[topi]
        else:
            mixw = topw * self.gate

        # ---------- ② 共享基底（公共通道）----------
        out = F.silu(xc @ self.W1_base) @ self.W2_base + self.b2   # [C,P,d]

        # ---------- ③ 拼：各自非线性 → 加权求和（≡ 隐层拼接）----------
        # 显存安全阀：need 是一次性 gather 的 [C,k,d,h_cell] 占用(MB)
        need = C * self.k * d * self.h_cell * 4.0 / (1024 ** 2)
        self.regularization = None
        if self.training and self.balance_weight:
            load = torch.bincount(topi.flatten(), minlength=self.n).to(logits.dtype)
            probability = logits.softmax(-1).mean(0)
            self.regularization = self.balance_weight * self.n * (probability * load / topi.numel()).sum()
        if self.training and self.orthogonal_weight and self.n > 1:
            weights = F.normalize(torch.cat((self.E1.flatten(1), self.E2.flatten(1)), 1), dim=1)
            gram = weights @ weights.T
            penalty = self.orthogonal_weight * gram.triu(1).square().sum() * 2 / (self.n * (self.n-1))
            self.regularization = penalty if self.regularization is None else self.regularization + penalty
        if self.composition != "parallel":
            comp = torch.zeros_like(out)
            previous = None
            for slot in range(self.k):
                ids = topi[:, slot]
                inp = xc + comp if self.composition in ("tandem", "cross_tandem") else xc
                hidden = F.silu(torch.bmm(inp, self.E1[ids]))
                if previous is not None and self.composition in ("cross", "cross_tandem"):
                    hidden = hidden * (1 + previous.roll(1, dims=-1).tanh())
                previous = hidden
                delta = torch.bmm(hidden, self.E2[ids])
                comp = comp + mixw[:, slot, None, None] * delta
            self._lowmem_used = True
        elif self.dispatch == "grouped":
            order = topi.flatten().argsort()
            chunks = order // self.k
            ordered = xc.index_select(0, chunks)
            ids, counts = topi.flatten()[order].unique_consecutive(return_counts=True)
            pieces = []
            for expert, block in zip(ids.tolist(), ordered.split(counts.tolist())):
                pieces.append(F.silu(block @ self.E1[expert]) @ self.E2[expert])
            weighted = torch.cat(pieces) * mixw.flatten()[order, None, None]
            comp = torch.zeros_like(out).index_add(0, chunks, weighted)
            self._lowmem_used = False
        elif need > self.mem_budget_mb:
            # 逐 slot：峰值 [C,d,h_cell]，为一次性版的 1/k
            comp = torch.zeros_like(out)
            for _i in range(self.k):
                E1i = self.E1.index_select(0, topi[:, _i])    # [C,d,h_cell]
                E2i = self.E2.index_select(0, topi[:, _i])    # [C,h_cell,d]
                _h = F.silu(torch.bmm(xc, E1i))               # [C,P,h_cell]
                comp = comp + mixw[:, _i][:, None, None] * torch.bmm(_h, E2i)
            self._lowmem_used = True
        else:
            E1s = self.E1[topi]                               # [C,k,d,h_cell]
            E2s = self.E2[topi]                               # [C,k,h_cell,d]
            hh = torch.matmul(xc.unsqueeze(1), E1s)           # [C,k,P,h_cell]
            hh = F.silu(hh)
            oo = torch.matmul(hh, E2s)                        # [C,k,P,d]
            comp = torch.einsum('ck,ckpd->cpd', mixw, oo)     # [C,P,d]
            self._lowmem_used = False
        out = out + comp

        # ---------- 诊断（沿用旧版口径，保证指标可比）----------
        if not self.sample_diagnostics:
            self._diag = {}
            self._last_mix = None
            return self.head(out.reshape(N, d)), {}
        wd = wiring.detach()
        self._last_mix = wd
        with torch.no_grad():
            self.mix_ema.mul_(0.99).add_(wd.mean(0).to(self.mix_ema.dtype) * 0.01)
            self.fitness_ema.mul_(0.99).add_(wd.mean(0).to(self.fitness_ema.dtype) * 0.01)
        sharp = wd.max(-1).values.mean().detach()
        eff_n = 1.0 / (wd * wd).sum(-1).mean().detach()
        _mean = 1.0 / self.n
        var_max = (1.0 / self.n) * (1 - _mean) ** 2 + \
                  ((self.n - 1) / self.n) * _mean ** 2
        wvar = wd.var(0).mean().detach()

        # 被选中忆点的多样性（体现“自发分工”）
        uniq = torch.unique(topi).numel()

        # ---- 新增诊断 ①：路由纯度 P = mean_tokens(Σ_i w_i²) ----
        #   purity_full 按全 n 路由分布计算（P∈[1/n,1]，与 eff_organs 互为倒数）
        #   purity_topk 按 top-k 重归一后的权重计算（P∈[1/k,1]，直接反映选中分工）
        purity_full = (wd * wd).sum(-1).mean().detach()
        _tk = topw.detach()
        _tk = _tk / _tk.sum(-1, keepdim=True).clamp_min(1e-9)
        purity_topk = (_tk * _tk).sum(-1).mean().detach()

        self._diag = {**cm,
                      "wiring_ent": -(wd * (wd + 1e-9).log()).sum(-1).mean().detach(),
                      "wiring_variance": wvar,
                      "wiring_var_norm": wvar / float(var_max),
                      "eff_organs": eff_n,
                      "mix_sharp": sharp,
                      "gate": self.gate.detach().mean(),
                      "gate_std": (self.gate.detach().std(unbiased=False)
                                   if self.per_expert_gate
                                   else torch.zeros(())),
                      "gate_min": (self.gate.detach().min()
                                   if self.per_expert_gate
                                   else self.gate.detach().reshape(())),
                      "gate_max": (self.gate.detach().max()
                                   if self.per_expert_gate
                                   else self.gate.detach().reshape(())),
                      "gate_mode": self.gate_mode,
                      "routing_purity_full": purity_full,
                      "routing_purity_topk": purity_topk,
                      "tau": (float(self.current_tau())
                              if not self.tau_learnable
                              else float(self.current_tau().detach())),
                      "tau_progress": float(self._tau_progress),
                      "uniq_experts": float(uniq),
                      "composed_width": float(self.k * self.h_cell),
                      "lowmem_used": getattr(self, "_lowmem_used", False),
                      "context_mode": self.context_mode,
                      "mem_need_mb": float(need)}
        return self.head(out.reshape(N, d)), {**self._diag, "wiring": wd}

    # ------------------------------------------------- 最低有效器官数约束
    @staticmethod
    def enforce_min_effective(w, K):
        """把 wiring 与均匀分布混合，使有效器官数 1/Σw² 精确等于 K。"""
        n = w.shape[-1]
        S2 = (w * w).sum(-1)
        A = S2 - 1.0 / n
        C = S2 - 1.0 / K
        a = torch.where(A.abs() > 1e-12,
                        (A - torch.sqrt((A * A - A * C).clamp_min(0.0))) / A.clamp_min(1e-12),
                        torch.zeros_like(S2))
        a = a.clamp(0.0, 1.0).unsqueeze(-1)
        return (1 - a) * w + a / n

    # ------------------------------------------------------------ 账本
    def flops_per_token(self):
        """每 token 的乘加次数（只算激活的 k 个专家 + 共享基底）。"""
        base = 2 * self.d * self.h * 2            # W1_base + W2_base
        experts = self.k * (2 * self.d * self.h_cell * 2)
        return base + experts

    def expert_params(self):
        """忆点库总容量（不激活也占显存，这是 MoE 的“总容量”）。"""
        return self.n * (self.d * self.h_cell + self.h_cell * self.d)

    def stats(self):
        return {
            "k": self.k, "h_cell": self.h_cell,
            "composed_width": self.k * self.h_cell,
            "flops_per_token": self.flops_per_token(),
            "expert_total_params": self.expert_params(),
            "gate": float(self.gate.detach().mean()),
            "gate_mode": self.gate_mode,
            "gate_params": int(self.gate.numel()),
            "router_temp_anneal": self.router_temp_anneal,
            "tau_schedule": self.tau_schedule,
            "tau_init": self.tau_init, "tau_final": self.tau_final,
            "tau_learnable": self.tau_learnable,
            "tau": (float(self.current_tau())
                    if not self.tau_learnable else float(self.current_tau().detach())),
        }
