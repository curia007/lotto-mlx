import numpy as np


def simulate(rng, count, n, k):
    ranks = rng.random((count, n))
    indices = ranks.argpartition(k-1, axis=1)[:, :k]
    y = np.zeros((count, n), dtype=np.float32)
    np.put_along_axis(y, indices, 1, axis=1)
    return y


def null_trials(rng, trials, length, n, k):
    # Bound temporary memory independently of the total trial count.
    batch = max(1, 1000000 // (length*n))
    for start in range(0, trials, batch):
        size = min(batch, trials-start)
        yield simulate(rng, size*length, n, k).reshape(size, length, n)
