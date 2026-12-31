import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim


class Predictor(nn.Module):
    def __init__(self, kind, n, window):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.layer = nn.LSTM(n, 32)
        elif kind == "mlp":
            self.layer = nn.Sequential(nn.Linear(n*window, 64), nn.ReLU(),
                                       nn.Linear(64, 32), nn.ReLU())
        elif kind == "transformer":
            self.embed = nn.Linear(n, 32)
            self.position = mx.random.normal((window, 32))*0.02
            self.layer = nn.TransformerEncoder(1, 32, 4, 64, dropout=0.0)
        else:
            raise ValueError(kind)
        self.output = nn.Linear(32, n)

    def __call__(self, x):
        if self.kind == "mlp":
            return self.output(self.layer(x.reshape(x.shape[0], -1)))
        if self.kind == "lstm":
            h, _ = self.layer(x)
        else:
            h = self.layer(self.embed(x)+self.position, mask=None)
        return self.output(h[:, -1])


def loss(model, x, y):
    return nn.losses.binary_cross_entropy(model(x), y, with_logits=True, reduction="mean")


def predict(kind, history, windows, k, epochs, seed, checkpoint=None):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    w, n = windows.shape[1:]
    model = Predictor(kind, n, w)
    optimizer = optim.Adam(learning_rate=0.003)
    step = nn.value_and_grad(model, loss)
    train = mx.array(np.lib.stride_tricks.sliding_window_view(history, w, axis=0)
                     .swapaxes(1, 2)[:-1].copy())
    targets = mx.array(history[w:])
    for _ in range(epochs):
        order = rng.permutation(len(history)-w)
        for i in range(0, len(order), 32):
            idx = mx.array(order[i:i+32].astype(np.int32))
            _, grad = step(model, train[idx], targets[idx])
            optimizer.update(model, grad)
            mx.eval(model.parameters(), optimizer.state)
    model.eval()
    if checkpoint is not None:
        model.save_weights(str(checkpoint))
    return probabilities(model, windows, k)


def probabilities(model, windows, k):
    logits = np.array(model(mx.array(windows.copy()))).astype(float)
    # A shared intercept enforces exactly k expected inclusions per draw.
    lo, hi = -50-logits.max(1, keepdims=True), 50-logits.min(1, keepdims=True)
    for _ in range(50):
        mid = (lo+hi)/2
        p = 1/(1+np.exp(-logits-mid))
        low = p.sum(1, keepdims=True) < k
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return p
