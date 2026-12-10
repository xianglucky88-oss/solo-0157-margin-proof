# Margin Proof · 项目规格

模型验证人员输入固定网络、基准向量与合法扰动空间。在浮点向外取整下传播上下界，按类别差值签发认证；逐级细分输入盒，可返回安全证明、实际反例或未定。

## API 与数据

面向小型 Dense、ReLU、Add 有向无环网络和有界盒。三种结果为 certified、counterexample、unknown。耗尽细分预算时可能留下未定区域。

公开入口为 `Box`、`certify`、`certify_many`、`explain`、`clamped_margins`、`classify`、`Add`、`Dense`、`Relu`、`output_margins`、`Network`、`forward`、`perturbation`、`propagate`、`radius_search`、`Status`、`smooth_certify`、`smoothing_schedule`、`explicit_schedule`、`SmoothingAggregator`、`LabelShard`、`CountShard`、`SmoothingCounts`、`SmoothingVerdict`、`smoothing_rule`、`clopper_pearson_lower`、`draw_label`、`draw_shard`、`noise_vector`、`Checkpoint`。

## 生产工作流

### 合法扰动空间

可通过 `python3 -B example.py clipped_inputs` 执行。逐维缩放后与合法输入域求交。
边界与不变量。拒绝原点位于合法域外的输入。舍入方向必须覆盖真实扰动端点。

### 仿射界与舍入

可通过 `python3 -B example.py dense_enclosure` 执行。用向外舍入覆盖角点。
边界与不变量。无法形成有限合法边界时明确拒绝。负权重会交换上下界角色。

### ReLU 状态

可通过 `python3 -B example.py activation` 执行。分别观察全正、全负和跨零单元。
边界与不变量。单元边界分类影响后续下界紧度。恰好为零需要一致的边界语义。

### 残差与解释

可通过 `python3 -B example.py residual` 执行。残差路径输出及逐层界可解释。
边界与不变量。形状不同的相加应拒绝。同一输入经不同路径会造成界相关性。

### 稳健分类结论

可通过 `python3 -B example.py certified` 执行。保守裕量严格满足时签发安全结论。
边界与不变量。裕量仅为零时需遵循同分约定。证书必须排除所有相关竞争类。

### 具体分类反例

可通过 `python3 -B example.py concrete_witness` 执行。反例点在合法盒内且精确执行确认翻转。
边界与不变量。仅有负区间下界时不能称为反例。浮点预测与精确差值可能在零附近分歧。

### 子盒细分证明

可通过 `python3 -B example.py refinement` 执行。细分后全部叶子可证明时才合并认证。
边界与不变量。预算不足保留未知。父盒覆盖、叶子结论和预算必须同时满足。

### 特征锁定影响

可通过 `python3 -B example.py feature_clamp` 执行。固定单个特征后重新计算最差裕量。
边界与不变量。改变输入域会改变解释结论。单特征改善量不能直接累加。

### 批量认证汇总

可通过 `python3 -B example.py coverage` 执行。区分通过、反例与未知并保留逐条状态。
边界与不变量。集合汇总不能吞掉未知。跨输入复用时域与目标标签可能不同。

### 认证半径搜索

可通过 `python3 -B example.py radius` 执行。在嵌套扰动域中报告认证半径与搜索上界。
边界与不变量。未知结果不能证明更大半径必然失败。证书下界和确定失败上界依据不同事实。

### 高斯平滑认证

可通过 `python3 -B example.py smoothing_centralized` 执行。调用方给定总推理预算与整次评估风险上限，检查点按 alpha-spending 切分风险（各 alpha 之和恰为风险上限），Clopper–Pearson 单侧下界超过二分时签发 Cohen 平滑类别与 L2 认证半径。
边界与不变量。反复查看证据后的总误报概率受并集界约束。证据不足或预算耗尽时保留未定。

### 分布式噪声抽样汇总

可通过 `python3 -B example.py smoothing_distributed` 与 `python3 -B example.py smoothing_ordered_shards` 执行。同一批有序抽样可切成 LabelShard 交给不同工作端，或由各端回报对齐检查点的 CountShard 直方图；聚合按索引区间而非到达顺序合并。
边界与不变量。结论与按原序使用同一认证规则的集中评估逐检查点一致，乱序回报、任意分片均不改变结论，重叠或越界分片被拒绝。

## 源码职责

- `marginproof/__init__.py`。公开 API 导出。
- `marginproof/affine.py`。实现 affine_bounds。
- `marginproof/box.py`。实现 Box。
- `marginproof/budget.py`。实现 box_budget。
- `marginproof/certify.py`。实现 certify。
- `marginproof/coverage.py`。实现 Coverage、certify_many。
- `marginproof/dimensions.py`。实现 dimensions。
- `marginproof/exact_forward.py`。实现 exact_forward。
- `marginproof/execution.py`。实现 execute。
- `marginproof/explain.py`。实现 explain。
- `marginproof/feature_impact.py`。实现 clamped_margins。
- `marginproof/graph_trace.py`。实现 reachable_layers。
- `marginproof/label.py`。实现 validate_label、classify。
- `marginproof/layers.py`。实现 Dense、Relu、Add。
- `marginproof/margin.py`。实现 output_margins、exact_margin。
- `marginproof/membership.py`。实现 radius_membership。
- `marginproof/midpoint.py`。实现 stable_midpoint、center。
- `marginproof/network.py`。实现 Network。
- `marginproof/norms.py`。实现 feature_scales。
- `marginproof/numeric.py`。实现 directed、add_bound、mul_bound。
- `marginproof/numeric_forward.py`。实现 forward。
- `marginproof/parameters.py`。实现 finite_vector、dense_parameters。
- `marginproof/perturbation.py`。实现 _project_endpoint、perturbation。
- `marginproof/probes.py`。实现 probe_points。
- `marginproof/propagation.py`。实现 Trace、propagate。
- `marginproof/radius.py`。实现 RadiusResult、radius_search。
- `marginproof/relu_bounds.py`。实现 ActivationCount、relu_bounds、activation_count。
- `marginproof/splitting.py`。实现 split。
- `marginproof/smoothing_certify.py`。实现 smooth_certify。
- `marginproof/smoothing_counts.py`。实现 SmoothingCounts。
- `marginproof/smoothing_math.py`。实现 regularized_beta、beta_quantile、normal_inverse_cdf。
- `marginproof/smoothing_noise.py`。实现 noise_vector、draw_label、draw_shard。
- `marginproof/smoothing_rule.py`。实现 SmoothingVerdict、clopper_pearson_lower、smoothing_rule。
- `marginproof/smoothing_schedule.py`。实现 Checkpoint、smoothing_schedule、explicit_schedule。
- `marginproof/smoothing_shards.py`。实现 LabelShard、CountShard、SmoothingAggregator。
- `marginproof/sum_bounds.py`。实现 sum_bounds。
- `marginproof/verdict.py`。实现 Status、Verdict。
- `marginproof/witness.py`。实现 Witness、find_witness。

## 验证边界

编译检查和十条生产工作流基于公开 API。工作流内的有限输入和断言用于本地复现。
