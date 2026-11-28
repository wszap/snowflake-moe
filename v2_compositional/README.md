# Snowflake MoE v2.0 — Compositional（忆点即连接）

**下一轮语言模型比较**：历史 v3–v8 结果存在学习率、优化器和粒度混杂，不能合并为架构结论。
新的 v8 非线性拼专家实验契约、运行命令和判定标准见
[V8_FAIR_EVALUATION.md](../docs/V8_FAIR_EVALUATION.md)。

**从稀疏轨迹学习反应分工**　在本目录运行 `python latent_catalysis.py --out latent_cpu.json`。
每个种子随机打乱隐藏的两组反应，训练用 96 个条件、3 个物质池、3 个观测时刻。
12 个连续系数从观测中学习，各反应共享一条随环境变化的分配方向。四位专家先拼参数，
总容量按初始 Vmax 加权归一，再积分一次网络。分组整体翻转在数学上等价，故记录绝对相关。
训练采用可求导的 FP64 中点积分；CPU 批推理可调用
`cpu_path(initial_amounts, model(context).detach().numpy())`，输入数组为 FP64、
每行一个案例。计时包括拼参数、转换和积分，按两种执行顺序交替比较。
[逐种子结果](latent_cpu.json)

设计依据与边界：有限分配的生物学动机来自
[Scott 等的资源分配研究](https://doi.org/10.1126/science.1192588)。
总 Vmax 约束是本项目对抽象网络的选择；从催化能力换算酶量需要独立的周转数。
[原始酶动力学及其再分析](https://pubmed.ncbi.nlm.nih.gov/21888353/)解释了
Vmax、Km 和酶浓度之间的关系。对隐藏分组的评价同时报告轨迹误差与方向恢复度，
因为部分观测可能给多套参数留下空间；见[Raue 等](https://pubmed.ncbi.nlm.nih.gov/19505944/)。

**催化能力分配实验**　在本目录执行 `python enzyme_experts.py --out catalytic_cpu.json`。
四个专家在原有动力学映射之外各学一个分配偏好，合计 55 个参数。每个案例用同一组权重拼出
动力学映射和分配系数。新增系数在两组交替编号的匿名反应之间调节容量，并按基础 Vmax
加权归一化。因此在给定整体倍率时，12 条反应的 Vmax 总和固定。这里的容量单位为速率，
真实细胞的蛋白质量、酶浓度和周转数需要分别测量。各条反应仍由同一个网络积分。

实验在均一和分组变化的合成规律下分别重新训练。输入和初始状态已知，训练仅使用带噪的
三个池在三个时间点的观测。评价使用独立条件下其余十个池的无噪参考轨迹。
模型包括原版拼专家、催化分配拼专家、相同参数量的 Dense 以及训练后关闭分配的消融。
测试用时按 32 个案例一批计。[原始结果](catalytic_cpu.json)

**稀疏观测反演**　在本目录运行 `python sparse_kinetics.py --out kinetics_sparse_cpu.json`。
每个案例的初始状态已知；之后仅在第 2、4、8 秒读取 3 个池，加入标准差 0.01 的独立高斯噪声。
96 个条件用于拟合，24 个验证条件用于挑选训练轮次。测试另取 32 个条件，主指标是其余
10 个池在第 1–8 秒相对高精度轨迹的 RMSE。训练和验证只使用稀疏读数，专家组合发生在
数值积分前。固定门控对照在同一批训练好的专家上应用训练集平均拼接比例。
计时按 **32 个案例一批** 报告，和早期逐例计时口径不同。[逐种子结果](kinetics_sparse_cpu.json)

**第二套规律的独立检验**　在本目录运行
`python audit_kinetics.py --out kinetics_locked_cpu.json`。每个种子重新训练，每种架构有 51 个参数；
256 个训练条件、24 个验证条件和 24 个测试条件独立生成。验证集在每例 0.5 ms 预算下选步长，
测试集沿用该值。耗时含参数预测和积分，取一次预热后五次测量的中位数。
[逐种子结果](kinetics_locked_cpu.json)保留全部候选工作点和测试时实际耗时。

- 架构：仿射映射的加权和作用于同一输入，与各仿射输出加权在代数上等价。
  实现先拼映射，非线性饱和反应由共享网络计算。新增的径向门按环境到各中心的距离分配权重，
  替换原线性门的 12 个参数。设计参考[局部专家](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf)
  和[局部调谐网络](https://doi.org/10.1162/neco.1989.1.2.281)。
- 化学与数学：在饱和速率式中，低底物浓度下的速率主要依赖 Vmax/Km，
  这两项可能互相补偿。此处对三个对数参数逐一扰动，用全状态轨迹的灵敏度矩阵检查局部区分度。
  对真实稀疏、有噪声观测的参数置信范围仍需单独估计。见[酶动力学原文译本](https://pubmed.ncbi.nlm.nih.gov/21888353/)
  和[动力学参数可辨识性](https://pubmed.ncbi.nlm.nih.gov/19505944/)。
- 统计与数值：步长选择和最终评价分离，以降低选择偏差。参考轨迹使用 DOP853；
  模型训练使用合成参数标签，本次比较衡量已知新规律下重新训练后的泛化。
  见[模型选择偏差](https://jmlr.org/papers/volume11/cawley10a/cawley10a.pdf)和
  [DOP853 算法说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html)。

**动力学参数对照**　在本目录执行
`python benchmark_kinetics.py --affine --seeds 10 11 12 13 14 --out kinetics_affine_cpu.json`。
新变体为四个专家各分配一张局部线性映射，按环境加权拼成一张映射后计算三类参数修正。
每个模型有 51 个可训练参数，每个种子用 256 个合成条件训练、12 个新条件评估。
单线程 CPU 计时包含参数预测和整条轨迹的积分，训练时间单独记录。
每个方法在三个实测步长中按预算选择工作点，因此结果属于探索性比较。
[五种子完整数据](kinetics_affine_cpu.json)包含逐参数误差、轨迹误差、物质漂移和耗时。

在本目录运行 `python simulate_wholecell.py --seconds 180` 可以观察一个抽象细胞如何消耗原料、积累生物量并按阈值分裂。输出记录细胞体积、ATP 浓度、七组物质和电荷的收支。模型继续追踪其中一个子细胞，另一个子细胞的物质保留在总账中。

用同一命令加 `--composed` 可打开拼专家对照。专家先共同调整动力学参数，随后同一套反应方程计算变化。初始参数修正为零，以便和参考轨迹核对。示例参数为演示值，真实物种的生长与预测精度需要独立实验数据校准。

> V1.010 的守恒更新层与科学边界见
> [`../docs/BIO_UPDATE_FOUNDATIONS.md`](../docs/BIO_UPDATE_FOUNDATIONS.md)。
> 它只在优化器区室之间搬运参数量加权预算，不改变本页定义的“先拼参数、再做一次非线性前向”。

> 生物/化学边界与“细胞环境”缺项见
> [`../docs/BIO_CHEM_CELL_ENVIRONMENT_AUDIT.md`](../docs/BIO_CHEM_CELL_ENVIRONMENT_AUDIT.md)；
> 本机线程、token 缓存和 XPU 状态见
> [`../docs/PERFORMANCE_LOCAL.md`](../docs/PERFORMANCE_LOCAL.md)。

> **忆点定义（v2.0）**：忆点**就是连接本身**。
> 器官身份由 `organelle_memory` 决定 → 高斯带通生成 `connect` → 折叠进路由 `wiring`。
> ⚠️ 与 v1.0 的「独立值槽」是**不同架构下的不同定义**，请勿混用。

---

## 架构：为什么是「拼」不是「选」

```python
U1 = matmul(wiring, W1_U.view(N,-1)).view(C,d,r)   # 先按 wiring 合成参数
xA = bmm(xc, U1)                                    # 再前向一次
```

**非线性在求和之后** —— 这是「拼专家」的数学定义，与 Top-K 的「选专家」本质不同。

---

## 主表：五条假设全 PASS

完整数据见 [RESULTS.md](RESULTS.md)。

| 假设 | 数值 | 统计 | 判定 |
|---|---|---|---|
| H1 架构是拼专家 | 数学事实 | — | ✅ |
| H2 自发组合 | eff = **25.73 ± 2.06** | 10 seeds，全部 > 23 | ✅ |
| H3 涌现而非强制 | loss **1.779**（无约束）vs 1.784 | 无约束更优 | ✅ |
| H4 分工真实存在 | core_stat = **+1.363 ± 0.029** | CI[1.342, 1.384]，d_z≈37 | ✅ |
| H5 效率碾压 | FLOPs **0.664x** | vs Top-K MoE | ✅ |

**H4 单样本 t 检验**：t = 147.9，df = 9，p ≪ 0.001。

### 最关键的一点

`--min-eff 8` 约束在真实 LM 任务上**根本没激活**（eff 25.7 ≫ K=8 ⇒ a=0）。
**模型自发使用约 26 个器官，且不加约束时 loss 更低。**

这比「加了约束才组合」强得多 —— 不需要任何强制机制。

---

## 参数量（逐项核算）

| 组件 | 计算 | 参数量 |
|---|---|---|
| embed | 98×128 | 12,544 |
| in_proj | 128×128 | 16,384 |
| head | 128×98+98 | 12,642 |
| **每个 SnowflakeB** | | **320,128** |
| └ memory | 384×128 | 49,152 |
| └ W1_U | 384×128×4 | **196,608** |
| └ W2_U | 384×32×4 | 49,152 |
| └ 其余 | | 25,216 |
| 细胞层 | 16 × 320,128 | 5,122,048 |
| **合计** | | **5,163,618** |

> ⚠️ 早期文档里的「3.6M」是错的。也**不是** v1.0 的 1,823,077（那是词级 CellMoE）。

---

## 效率

| 规模 | FLOPs 比值 | 含义 |
|---|---|---|
| tiny | **0.664x** | 便宜 33.6% |
| mid | 0.457x | 便宜 54.3% |
| large | 0.385x | 便宜 61.5% |

⚠️ **理论计算，未经 wall-clock 实测**。当前 DCU 算力利用率约 7.4%，
瓶颈在 kernel launch / sync，理论优势未必兑现为实际加速。

---

## Reproduction

V1.010 / A 路线的矩阵运行守恒、压力驱动和冻结三臂各 5 个种子，
逐条验证资源轨迹，并自动生成配对统计。当前本地结果：B 基线平均
`4.563620882`，C 压力驱动平均 `4.563223052`，配对 `C-B=-0.000397830`，
95% CI `[-0.00117742, +0.00038176]`，3 胜 2 负，结论为 **inconclusive**；
D 冻结对照与 B 的 gap 为 0。

```bash
bash run_step34_A.sh

# 已有结果可单独复核；95% 配对区间跨 0 时结论固定为 inconclusive
python3 analyze_step34_A.py --outdir output/v4 --prefix st34 \
    --write output/v4/st34_A_summary.json
```

```bash
# 摸底
python train_lock60.py --scale tiny \
    --data <TinyStories.txt> \
    --delta-scale 0.5 --no-bf16 --fix-mojibake \
    --max-steps 3000 --seed 0 --save-ckpt ckpt.pt

# ablation（从 ckpt 恢复，不用重训）
python train_lock60.py --scale tiny --no-bf16 --eval-only ckpt.pt

# dense baseline 对照
python dense_baseline.py --data <TinyStories.txt> --scale-sweep
python dense_baseline.py --data <TinyStories.txt> --L 5 --d 288 --sweep
python compare_dense.py --dense output/dense

# 六个陷阱验证
python verify_six_traps.py
```

## 数据清洗

TinyStories 原始数据含 mojibake（UTF-8 双重编码）：

```
… (U+2026) → utf8 e2 80 a6 → latin-1 误读 "â\x80¦" → 再存 utf8 c3a2c280c2a6
```

`--fix-mojibake` 做 cp1252 round-trip 修复：**vocab 100 → 98**。
影响极小（0.06% token），loss 改善 0.005。

---

## 已知局限

1. **FLOPs 0.664x 是理论值**，未实测 wall-clock。
2. **字符级口径**，与 v1.0 词级 PPL **不可比**（loss 1.788 ⇒ ppl ≈ 5.95）。
3. **陷阱 2、4 的幅度仍为单 seed**，机制已验证（`verify_six_traps.py` 可复跑），
   具体数值需补 8~13 seeds。
