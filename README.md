# Margin Proof

模型验证人员输入固定网络、基准向量与合法扰动空间。在浮点向外取整下传播上下界，按类别差值签发认证；逐级细分输入盒，可返回安全证明、实际反例或未定。

## Linux 快速开始

需要 Python 3.11.2。实现只使用标准库。在仓库根目录运行全部样例，或传入一个工作流名称。

```sh
python3 --version
python3 -m compileall -q marginproof example.py
python3 -B example.py
python3 -B example.py clipped_inputs
```

应用可以从 `marginproof` 导入公开 API。`example.py` 展示输入对象的构建与输出解释，结果以 JSON 打印。

## 可运行工作流

| 标识 | 场景 | 可观察结果 |
| --- | --- | --- |
| `clipped_inputs` | 合法扰动空间 | 逐维缩放后与合法输入域求交 |
| `dense_enclosure` | 仿射界与舍入 | 用向外舍入覆盖角点 |
| `activation` | ReLU 状态 | 分别观察全正、全负和跨零单元 |
| `residual` | 残差与解释 | 残差路径输出及逐层界可解释 |
| `certified` | 稳健分类结论 | 保守裕量严格满足时签发安全结论 |
| `concrete_witness` | 具体分类反例 | 反例点在合法盒内且精确执行确认翻转 |
| `refinement` | 子盒细分证明 | 细分后全部叶子可证明时才合并认证 |
| `feature_clamp` | 特征锁定影响 | 固定单个特征后重新计算最差裕量 |
| `coverage` | 批量认证汇总 | 区分通过、反例与未知并保留逐条状态 |
| `radius` | 认证半径搜索 | 在嵌套扰动域中报告认证半径与搜索上界 |
| `column_training` | 分列区间训练 | 最大交叉熵损失、逐端参数梯度与集中训练逐位一致 |

面向小型 Dense、ReLU、Add 有向无环网络和有界盒。三种结果为 certified、counterexample、unknown。耗尽细分预算时可能留下未定区域。

## 分列区间训练（可微）

在区间认证之外，`marginproof.training` 提供可训练的区间鲁棒目标：每条样本的损失取现有得分区间盒 `[lower, upper]` 允许的最大交叉熵。对真实标签 `y`，最大值在最差角点取得——真实类 logit 取下界 `lower[y]`，竞争类取上界 `upper[c]`（`c != y`）；全批损失按样本平均。反向传播沿区间界规则（负权重交换端点、ReLU 端点截断、Add 求和）计算全部 Dense 参数梯度，在 ReLU 跨零或零权重等折点之外与有限差分一致。

`marginproof.columns` 面向采集端分列保管的部署形态：

- `ColumnEndpoint(name, columns, ids, lower, upper)`：一个采集端持有若干规范输入列，区间行按样本身份 `ids` 对齐，行顺序可任意。
- `ColumnPartition(width, endpoints)`：校验各端列不重不漏覆盖全部输入列、各端样本身份集合一致。
- `distributed_training(network, partition, labels, sample_ids=...)`：各端本地计算所属列的向外舍入仿射项，协调端按规范列序重放得到与集中传播逐位相同的得分盒； trunk 反向消息回到前端 Dense 后，各端用本地区间计算自己负责的权重列梯度。返回 `DistributedTrainingResult(loss, gradients, endpoint_gradients, ...)`，其中 `gradients` 是按规范列拼回的完整梯度，`endpoint_gradients` 是各端切片。

重排端点内列顺序、改变分列分组或打乱样本行顺序后，损失与梯度仍与 `interval_training(network, 装配后的 Box 批次, labels)` 完全一致（浮点运算顺序由列项重放保持）。辅助入口包括 `partition_boxes`、`assemble_box`、`IntervalTrainer`、`sgd_step`、`train_interval`，以及别名模块 `marginproof.interval_train`、`marginproof.distributed`。

```sh
python3 -B example.py column_training
python3 -m unittest discover -s tests -v
```

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
