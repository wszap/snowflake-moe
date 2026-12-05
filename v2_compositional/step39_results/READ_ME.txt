论文数据索引 / Step39 / 2026-12-04

解压后进入 wholecell-dev/v2_compositional。保留原始目录，使用新目录复跑：
  python step39.py rerun39
  python analyze_step39.py rerun39
只重新统计原始数据：python analyze_step39.py step39_results
环境版本见 protocol.json，依赖 PyTorch CPU 与 NumPy。源码以文件快照为准；
git_base 只表示基础提交，不包含本地修改。source/ 是训练启动时快照，
分析和封包脚本在上级目录。ZIP 根目录 SHA256.json 覆盖所有其他文件。

主比较为 mixed 训练内，relay 减 direct 的 joint 正确率（百分点）。
两种答法共用同一检查点。两种训练各 600+120 步，AdamW，batch 32；
mixed 各半单步和两步，single 仅单步。更新阶段均 25% 复习。
单步组直接回答两步题有输入分布差异，仅作为补充。接力顺序由程序给出，
第二步使用模型预测的离散位置，不使用正确中间答案。该组未测试均分拼接。
任务为七格圆环；token 7..12 对应位移 1..6，更新后 7 改为位移 3；
13 表示无第二步。留出 7 与 11、12 的双向组合和所有起点。
这是重复利用 Step37 的测试设计、另换五个种子的探索性对照，
不是独立新任务，也不能证明模型自行学会拆题或自然语言迁移。

protocol.json: 全部题目、标签、分组、环境与训练源码指纹。
编号_模式_阶段.pt: model、optimizer 和 PyTorch CPU RNG。
同名 JSON: 每步样本索引 stream、逐题预测、阶段训练秒数与所有计时。
预测三列为直接答案、接力中间位置、接力答案。每轮批量28，交替先后顺序；
计时为 CPU 墙钟纳秒，含接力构造输入与取最大值，不含读盘、核对或训练。
每种答法先预热5轮，再取30轮中位数；跨种子再取中位数。
predictions.csv: 逐题展开；by_seed.csv: 答对次数，ms 为批耗时。
joint = 同题改前改后都对；strict_joint 还要求两次中间位置都对；
stale = 更新后给出原答案。stable 为140道不涉及改动的组合。
summary.json: 准确率为百分数，差值数组为均值、配对t区间下限、上限。
统计单位是种子，固定题目不当作独立重复。没有记录逐步训练损失或完整 logits。

历史目录为当时留存的记录：Step35 有 A 阶段检查点；Step36 复用它们；
Step37/38 未保存训练权重。历史源码曾迭代，不保证当前文件等同旧快照。
两个历史语料仅供本地复核 Step35/36，Step39 不使用；公开分发前另核语料许可。
