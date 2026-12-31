import numpy as np
from .models import predict


def score(y, p):
    p = np.clip(p, 1e-10, 1-1e-10)
    return dict(brier=float(np.mean((p-y)**2)),
                log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))))


def evaluate(y, k, window, holdout, folds, epochs, seed, kinds=("lstm","transformer","mlp")):
    start = len(y)-holdout
    n = y.shape[1]
    windows = np.lib.stride_tricks.sliding_window_view(y, window, axis=0).swapaxes(1, 2)
    probs = {"uniform": np.full((holdout, n), k/n),
             "rolling": (windows[start-window:-1].sum(1, dtype=float)+20*k/n)/(window+20)}
    for kind in kinds:
        blocks = []
        for f, ids in enumerate(np.array_split(np.arange(start, len(y)), folds)):
            blocks.append(predict(kind, y[:ids[0]], windows[ids-window], k, epochs, seed+f))
        probs[kind] = np.concatenate(blocks)
    return {name: score(y[start:], p) for name, p in probs.items()}, probs
