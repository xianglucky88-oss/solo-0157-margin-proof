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
| `smoothing_centralized` | 高斯平滑认证 | 预算与风险上限下报告平滑类别和 L2 半径，耗尽则未定 |
| `smoothing_distributed` | 分布式噪声汇总 | 各端直方图乱序回报，合并结论与集中评估一致 |
| `smoothing_ordered_shards` | 有序抽样分片 | 同一批有序抽样任意切分，逐检查点结论一致 |
| `smoothing_abstains` | 预算耗尽未定 | 证据不足时不签发类别与半径 |

面向小型 Dense、ReLU、Add 有向无环网络和有界盒。三种结果为 certified、counterexample、unknown。耗尽细分预算时可能留下未定区域。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
