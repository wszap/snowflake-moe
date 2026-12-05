# v8 非线性拼专家：下一轮可证伪实验

本机 [1,000 步原始曲线](../v2_compositional/speed_curves_cpu.json) 和 [3,000 步原始曲线](../v2_compositional/speed_curves_3000_cpu.json) 各有四种模型、十个配对种子。前者每次训练使用 64,000 个 token，后者使用 192,000 个。对应汇总见[实测报告](EXPERT_SPEED_EXPERIMENTS.md)。旧 V100 五种子记录为 1,000 步。

## 已修正的前提

历史 v3–v8 数字不能再用于宣称架构优劣：Snowflake 脚本在总步数的前 10% 就把学习率衰减至底值，
同时有辅助连接图损失和全局梯度裁剪；旧 dense 脚本则使用不同的 AdamW `beta2`。这些都是优化条件，
不是模型能力。历史 JSON 仍是历史记录，但不能与本轮结果合并统计。

`train_v8.py` 现在默认每个 token 单独选出 `k` 个专家（`--chunk 1`），使用全程 warmup + cosine 曲线，
默认关闭辅助损失和全局裁剪。`context_mode=direct` 删除每步 `N×N` 器官图；路由仍计算全部 key 的分数，
但只实例化并执行 top-k 的专家载荷。因此它是“稀疏载荷计算”，不是“路由零成本”。

这和经典稀疏 MoE 的可检验承诺一致：条件计算要在激活少数子网络时换取容量，且必须把路由、通信和训练稳定性
计入总成本。[Shazeer 等](https://arxiv.org/abs/1701.06538)
和 [Fedus 等](https://arxiv.org/abs/2101.03961) 都把这些作为系统问题，而非仅报告参数量。

## 必须一起运行的四组

所有组必须使用同一份清洗后的文本、同一训练/验证切分、相同 token 数、同一 5 个 seed、相同 AdamW、
相同学习率曲线、相同精度、位置编码和相同评估 batch。每组记录参数量、token/s、step 毫秒、验证 loss 和每个 seed 的原始 JSON。

| 组 | 要回答的问题 | 合格判据 |
| --- | --- | --- |
| Dense Transformer | 成熟 FFN 的性能/速度下界 | 位置表长度=实际 `seq`，以 `--ff` 匹配参数量 |
| v3 参数拼接 | 旧低秩组合是否本身受限 | 与 v8 相同训练契约 |
| v8 非线性拼接 | `Σ w_i σ(xE1_i)E2_i` 是否比低秩混参更有用 | gate 非零、激活专家随输入变化 |
| v8 connected | 器官图是否值得它的 `N²` 成本 | 若不改善 loss/秒则不进入主模型 |

建议先用相同 `d/L/seq/bs` 作 200 步冒烟，验证因果检查、loss 曲线和配置指纹；再运行完整预算。
示例（为精度一致，v8 显式 fp32）：

```powershell
python train_v8.py --data DATA.txt --no-bf16 --seed 0 --tag v8_direct_s0
python train_v8.py --data DATA.txt --no-bf16 --context-mode connected --seed 0 --tag v8_graph_s0
python train_v3.py --data DATA.txt --no-bf16 --seed 0 --tag v3_s0
python dense_baseline.py --data DATA.txt --seed 0 --beta2 0.95
```

`--chunk 32`、`--aux-loss` 和 `--clip-grad-norm` 是独立消融，不得混进主比较；一旦启用，四组都必须相同。

首轮 V100 五种子筛选的原始汇总、可说与不可说的边界见
[V8_GPU_SMOKE_20261128.md](V8_GPU_SMOKE_20261128.md)。

## 与“全细胞”分支的边界

v8 是字符语言模型，不是细胞。有限池动力学分支才可以讨论物质守恒、酶浓度和可辨识性；它也仍只是抽象网络，
不能据此声称模拟真实全细胞。尤其在稀疏观测下，先做结构/实际可辨识性检查，再把参数解释为生物量；
[Raue 等](https://pubmed.ncbi.nlm.nih.gov/19505944/)给出了这一点的标准理由。对动力学参数而言，
`Vmax/Km` 与酶初始浓度会耦合，不能把一个拟合修正直接叫作酶量；参见
[Michaelis–Menten 原文再分析](https://pubmed.ncbi.nlm.nih.gov/21888353/)。
