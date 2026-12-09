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

面向小型 Dense、ReLU、Add 有向无环网络和有界盒。三种结果为 certified、counterexample、unknown。耗尽细分预算时可能留下未定区域。

## 追加交付：多站审核员狄利克雷积分联合训练（`reviewjoint`）

在本仓库既有 `marginproof` 分类网络之外，新增独立标准库包 `reviewjoint/`，实现“同一审核员跨站标注 + 部分工件复核结论（已知真实类）”的两类记录联合训练：网络 softmax 概率描述真实类别，复核结论走交叉熵；给定真实类，审核员标注概率按调用方指定的狄利克雷先验积分（提供 `mixture` / `soft_dm` / `exact` 三种口径），交付全批负对数似然与对网络参数的解析梯度（均通过中心有限差分核对），并提供对 `marginproof.Network` 的图反向适配器与 Adam/SGD 训练。

```sh
python3 -B verify_reviewjoint.py          # 72 项检查，全部通过
python3 -B example_reviewjoint.py         # 六个工作流，JSON 结果
python3 -B example_reviewjoint.py joint_training
```

接口、公式与模块职责见 [reviewjoint/README.md](reviewjoint/README.md)。原有 `marginproof` 包与 `example.py` 未改动，十条工作流仍全部通过。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
