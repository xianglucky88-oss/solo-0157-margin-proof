# reviewjoint · 多站审核员标注的狄利克雷积分联合训练

标准库实现（Python 3.11，无 numpy/torch 依赖）。对应任务：

> 同一位审核员在多个站给工件打标签，部分工件的真实类别另有复核结论；
> 网络类别概率描述真实类别，复核结论作为已知类别计入联合似然；给定真实
> 类别，同一审核员的标注概率跨站共用；训练目标是按指定狄利克雷先验将该
> 概率积分后的全批负对数似然，并交付损失与对网络参数的梯度。

## 模型与目标

- 类别数 `K`。网络对特征 `x` 输出 logits `z(x)`，`p_k(x)=softmax(z)_k`
  描述真实类别 `Y=k`。
- 复核结论记录 `(x_g, y_g*)` 的真实类已知，贡献普通交叉熵：
  `L_gold = -Σ_g log p_{y_g*}(x_g)`。
- 审核标注记录 `(x_i, r_i, a_i)`：`r_i` 为审核员 id（跨站相同 id 即同一
  审核员，标注律跨站共用），`a_i` 为观测标签。给定真实类 `k`，审核员
  `r` 的标注概率向量 `q_{r,k} = P(Z=j|Y=k,R=r)` 带**调用方指定**的
  狄利克雷先验 `q_{r,k} ~ Dirichlet(α_{r,k})`，`α>0` 固定不训练。

### 三种积分口径（`mode`）

1. `mixture`（默认，可扩展，单条积分的精确闭式）：
   单条标注对 `q` 的积分为狄利克雷均值
   `m_{r,k,a} = α_{r,k,a} / Σ_j α_{r,k,j}`，再与网络真实类概率混合：

   ```
   L_rev = -Σ_i log( Σ_k p_{i,k} · m_{r_i,k,a_i} )
   ```

   解析梯度（`w_{i,k}` 为混合后验权重）：
   `∂L_rev/∂z_{i,l} = p_{i,l} - w_{i,l}`。

2. `soft_dm`（跨站共用 `q` 的整批狄利克雷–多项证据，软计数）：
   按 `(审核员, 真实类)` 跨站汇总软计数
   `c_{r,k,j} = Σ_{i:r_i=r} p_{i,k} 1[a_i=j]`，对共用 `q` 只积分一次：

   ```
   E_{r,k} = log B(α_{r,k}+c_{r,k}) - log B(α_{r,k})
   L_rev   = -Σ_{r,k} E_{r,k}
   ```

   其中 `B(a)=∏Γ(a_j)/Γ(Σa_j)`；计数梯度用 `digamma` 闭式给出，
   再经 softmax 链式回传。

3. `exact`（字面意义的全批边缘似然，仅小批）：
   枚举全部审核记录的潜在真实类指派 `y∈{0..K-1}^N`，每项为
   `∏_i p_{i,y_i} · ∏_{r,k} DM(n_{r,k}(y); α_{r,k})`，对数和取负。
   用于正确性预言机与极小算例；指派数超过 100 000 时明确报错。

总损失 `L = L_rev + L_gold`。`reduction='sum'`（默认）即“全批负对数
似然”的字面值，返回梯度与该标量严格对应；`reduction='mean'` 对损失和
梯度同除以记录总数。

## 快速验证

在 `/workspace` 下：

```sh
python3 -B verify_reviewjoint.py          # 72 项断言：公式/求积/梯度检查/不变量/训练/适配器
python3 -B example_reviewjoint.py         # 六个可运行工作流，输出 JSON
python3 -B example_reviewjoint.py joint_training
python3 -m compileall -q reviewjoint example_reviewjoint.py verify_reviewjoint.py
```

已验证（本机实际运行结果）：

- 三种模式、`K=2/3`、`sum/mean` 下，解析梯度与中心有限差分最大绝对误差
  均 `< 6e-9`；`mean` 梯度恰为 `sum` 梯度 `/N`。
- 狄利克雷–多项证据与整数上升阶乘乘积、与 Simpson 数值积分一致。
- `exact` 模式与独立暴力枚举预言机损失差为 `0.0`。
- 同一批记录拆到不同站/换站序/合并站，损失与梯度不变（审核员 id 跨站
  共用键）。
- 合成三站三审核员场景（72 条审核 + 18 条复核结论）：Adam 全批训练后
  损失 `1.375 → 0.585`，留出真实类准确率 `0.03 → 0.98`；`soft_dm`
  口径 `1.45 → 0.46`、准确率 `0.98`。
- 复用工作区已有 `marginproof.Network`（Dense-ReLU-Dense）：图前向与
  `marginproof.forward` 一致，适配器梯度 FD 误差 `< 4e-9`，Adam 训练后
  留出准确率 `0.09 → 1.00`。
- 原有 `python3 -B example.py` 十条 marginproof 工作流仍全部通过。

## 用法

```python
from reviewjoint import (Station, ReviewConclusions, build_joint_data,
                         DirichletPrior, init_mlp,
                         joint_loss_and_gradients, Trainer)

# 各站保留原始特征与标注；reviewers 是逐记录的审核员 id（跨站同名即同一人）
stations = [
    Station('station-A', features=[(0.1, 0.2, ...), ...],
            labels=[0, 1, ...], reviewers=['r1', 'r1', 'r2', ...]),
    Station('station-B', features=[...], labels=[...],
            reviewers=['r1', 'r3', ...]),   # r1 在 A、B 两站共用
]
conclusions = ReviewConclusions(features=[...], labels=[0, 2, ...])  # 复核结论
data = build_joint_data(stations, conclusions, classes=3)

# 指定狄利克雷先验：alpha[审核员][真实类][观测标签]，必须全正
prior = DirichletPrior.per_reviewer({
    'r1': ((7.8, 1.8, 1.4),   # true class 0 -> observed labels 0,1,2
           (1.96, 7.56, 1.42),
           (1.4, 1.7, 6.95)),
    'r2': {...},
})
# 也可用 DirichletPrior.confusion(KxK 共享矩阵) / .uniform(K, concentration)
# 或直接传 KxK 矩阵 / {rid: KxK} 原生结构。

net = init_mlp((4, 12, 3), seed=0)          # 或任意同构 Dense/ReLU MLP
result = joint_loss_and_gradients(
    data, net, prior, mode='mixture', reduction='mean')
loss, grads = result                        # grads[i] = [dW(out,in), db(out)]
# grads 与 net.layers 的参数树同形，可直接喂给 SGD/Adam：
from reviewjoint import Adam
opt = Adam(lr=0.03)
opt.step(net, result.gradients)

# 或一步到位：
trainer = Trainer(data, prior, sizes=(4, 12, 3), mode='mixture',
                  reduction='mean', optimizer='adam', lr=0.03)
trainer.fit(epochs=250)
```

对接工作区已有的分类网络 `marginproof.Network`（冻结 dataclass，适配器
按 Dense/ReLU/Add 图做反向并返回逐层梯度，训练后返回新网络）：

```python
from marginproof import Network, Dense, Relu
from reviewjoint import (marginproof_joint_loss_and_gradients, margin_train)

mp_net = Network(4, (
    Dense('h', 'input', ((...), ...), (...)),
    Relu('gate', 'h'),
    Dense('logits', 'gate', ((...), ...), (...)),
), 'logits')
res = marginproof_joint_loss_and_gradients(mp_net, data, prior, mode='mixture')
loss, grad_by_layer = res.loss, res.gradients     # {'logits': (dW, db), ...}
new_net, losses = margin_train(mp_net, data, prior, steps=200, lr=0.03)
```

## 模块职责

| 文件 | 职责 |
| --- | --- |
| `reviewjoint/data.py` | `Station`（各站原始特征/标注/审核员）、`ReviewConclusions`、`JointData` 校验与跨站合并 |
| `reviewjoint/dirichlet.py` | `log_beta`、`digamma`、`dirichlet_mean`、`dm_logevidence` 及其计数梯度、上升阶乘 |
| `reviewjoint/prior.py` | `DirichletPrior`（共享/逐审核员）与 `coerce_prior` 对齐审核员顺序 |
| `reviewjoint/network.py` | 标准库 MLP（Dense+ReLU）、稳定 softmax、带缓存前向、精确反向、参数向量互转 |
| `reviewjoint/objective.py` | 三种积分口径的全批联合 NLL 与对 logits 的解析梯度、`joint_loss_and_gradients` |
| `reviewjoint/gradcheck.py` | 中心有限差分梯度检查 |
| `reviewjoint/train.py` | `SGD`、`Adam`、`Trainer` 全批训练 |
| `reviewjoint/margin_adapter.py` | 对 `marginproof.Network` DAG 的前向/反向、梯度字典、Adam/SGD 训练 |
| `example_reviewjoint.py` | 六个可运行工作流（JSON 输出） |
| `verify_reviewjoint.py` | 72 项独立检查 |

## 边界与约定

- 所有 α 分量必须严格为正；特征必须有限且同宽；标签为 `[0,K)` 整数；
  同一批数据内所有记录特征宽度一致。
- `exact` 仅用于小批（`K^N ≤ 100000`）；常规训练用 `mixture` 或
  `soft_dm`，二者梯度均通过有限差分核对。
- 梯度只对网络参数；狄利克雷 α 是指定先验（超参），`q` 已积分掉，不
  作为可训练参数。
- 不修改既有 `marginproof/` 包与 `example.py`；新功能全部位于
  `reviewjoint/`、`example_reviewjoint.py`、`verify_reviewjoint.py`。
