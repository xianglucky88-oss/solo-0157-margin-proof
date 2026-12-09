"""Full-batch training drivers built on :func:`joint_loss_and_gradients`."""

from dataclasses import dataclass, field

from .network import init_mlp
from .objective import joint_loss_and_gradients


class SGD:
    """Vanilla full-batch gradient descent over the nested parameter tree."""

    def __init__(self, lr=0.05):
        self.lr = float(lr)

    def step(self, mlp, grads):
        for layer, (d_w, d_b) in zip(mlp.layers, grads):
            for row, g_row in zip(layer.weights, d_w):
                for i in range(len(row)):
                    row[i] -= self.lr * g_row[i]
            for o in range(len(layer.bias)):
                layer.bias[o] -= self.lr * d_b[o]


class Adam:
    """Adam over the same nested tree (stdlib only)."""

    def __init__(self, lr=0.02, betas=(0.9, 0.999), eps=1e-8):
        self.lr = float(lr)
        self.b1, self.b2 = betas
        self.eps = eps
        self.m = None
        self.v = None
        self.t = 0

    def _state_like(self, mlp):
        return (
            [
                ([[0.0] * len(row) for row in layer.weights],
                 [0.0] * len(layer.bias))
                for layer in mlp.layers
            ],
            [
                ([[0.0] * len(row) for row in layer.weights],
                 [0.0] * len(layer.bias))
                for layer in mlp.layers
            ],
        )

    def step(self, mlp, grads):
        if self.m is None:
            self.m, self.v = self._state_like(mlp)
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for li, (layer, (d_w, d_b)) in enumerate(zip(mlp.layers, grads)):
            m_w, m_b = self.m[li]
            v_w, v_b = self.v[li]
            for o, row in enumerate(layer.weights):
                for i in range(len(row)):
                    g = d_w[o][i]
                    m_w[o][i] = self.b1 * m_w[o][i] + (1 - self.b1) * g
                    v_w[o][i] = self.b2 * v_w[o][i] + (1 - self.b2) * g * g
                    m_hat = m_w[o][i] / bc1
                    v_hat = v_w[o][i] / bc2
                    row[i] -= self.lr * m_hat / (v_hat ** 0.5 + self.eps)
            for o in range(len(layer.bias)):
                g = d_b[o]
                m_b[o] = self.b1 * m_b[o] + (1 - self.b1) * g
                v_b[o] = self.b2 * v_b[o] + (1 - self.b2) * g * g
                m_hat = m_b[o] / bc1
                v_hat = v_b[o] / bc2
                layer.bias[o] -= self.lr * m_hat / (v_hat ** 0.5 + self.eps)


@dataclass
class TrainHistory:
    losses: list = field(default_factory=list)
    loss_review: list = field(default_factory=list)
    loss_gold: list = field(default_factory=list)


class Trainer:
    """Run full-batch joint training and record the loss curve."""

    def __init__(self, data, prior, sizes=(4, 12, 3), seed=0,
                 mode='mixture', reduction='mean', optimizer='adam', lr=None):
        self.data = data
        self.prior = prior
        self.mode = mode
        self.reduction = reduction
        self.network = init_mlp(sizes, seed=seed)
        if optimizer == 'adam':
            self.optimizer = Adam(lr=0.02 if lr is None else lr)
        elif optimizer == 'sgd':
            self.optimizer = SGD(lr=0.05 if lr is None else lr)
        else:
            raise ValueError("optimizer must be 'adam' or 'sgd'")
        self.history = TrainHistory()
        self.step_count = 0

    def evaluate(self):
        return joint_loss_and_gradients(
            self.data, self.network, self.prior,
            mode=self.mode, reduction=self.reduction)

    def step(self):
        result = self.evaluate()
        self.optimizer.step(self.network, result.gradients)
        self.step_count += 1
        self.history.losses.append(result.loss)
        self.history.loss_review.append(result.loss_review)
        self.history.loss_gold.append(result.loss_gold)
        return result.loss

    def fit(self, epochs=300, log_every=0, callback=None):
        for epoch in range(epochs):
            loss = self.step()
            if log_every and (epoch % log_every == 0 or epoch == epochs - 1):
                print(f'[epoch {epoch:4d}] loss={loss:.6f} '
                      f'review={self.history.loss_review[-1]:.6f} '
                      f'gold={self.history.loss_gold[-1]:.6f}')
            if callback is not None:
                callback(self, epoch, loss)
        return self.history
