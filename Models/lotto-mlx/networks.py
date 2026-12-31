import numpy as np
import mlx.core as mx
import mlx.nn as nn
NAMES=range(5)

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

class DigitMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(480,64), nn.ReLU(),
                                    nn.Linear(64,32), nn.ReLU(), nn.Linear(32,30))

    def __call__(self, x):
        return self.layers(x.reshape(-1,480))

def unique_picks(f):
    # Reserve all existing choices before assigning replacements.
    p = np.asarray(f['probs'])
    picks = [''.join(map(str,row)) for row in p.argmax(-1)]
    reserved = set(picks)
    for i, pick in enumerate(picks):
        if pick in picks[:i]:
            joint = np.einsum('i,j,k->ijk', *p[i]).ravel()
            joint[[int(v) for v in reserved]] = -1
            picks[i] = f'{joint.argmax():03d}'
            reserved.add(picks[i])
    if len(set(picks)) != len(NAMES):
        raise ValueError('Expected five distinct picks')
    return picks
