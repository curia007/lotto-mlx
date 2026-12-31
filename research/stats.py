import numpy as np
from .simulation import null_trials


def metrics(y, k):
    counts = y.sum(axis=1, dtype=float)
    overlap = (y[:, 1:]*y[:, :-1]).sum(axis=(1, 2), dtype=float)
    expected = (y.shape[1]-1)*k*k/y.shape[2]
    return np.column_stack((counts.var(axis=1), abs(overlap-expected)))


def analyze(y, k, trials, seed):
    observed = metrics(y[None], k)[0]
    extreme = np.zeros(2)
    for batch in null_trials(np.random.default_rng(seed), trials, *y.shape, k):
        extreme += (metrics(batch, k) >= observed).sum(axis=0)
    return dict(counts=y.sum(axis=0).astype(int).tolist(),
                frequency_dispersion_p=float((1+extreme[0])/(1+trials)),
                consecutive_overlap_p=float((1+extreme[1])/(1+trials)))
