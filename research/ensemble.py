import numpy as np


def blend(lstm, transformer):
    return (np.asarray(lstm, dtype=float) + np.asarray(transformer, dtype=float)) / 2


def combine(models, weights=None):
    result = {}
    for color, k in [('white', 5), ('red', 1)]:
        w = weights[color] if weights else 0.5
        p = (w*np.array(models['lstm'][color]['probabilities']) +
             (1-w)*np.array(models['transformer'][color]['probabilities']))
        picks = np.argsort(-p, kind='stable')[:k] + 1
        result[color] = dict(picks=sorted(picks.tolist()), probabilities=p.tolist())
    return result


WINDOW = 20


def weight(samples):
    """Minimize mean Brier loss with shrinkage toward equal weighting."""
    if not samples:
        return 0.5
    a, b, y = np.asarray(samples[-WINDOW:], dtype=float).transpose(1, 0, 2)
    diff = a-b
    energy = np.sum(diff**2)
    if energy < 1e-15:
        return 0.5
    shift = np.sum(diff*(y-(a+b)/2)) / energy
    return float(np.clip(0.5 + shift*len(a)/(len(a)+10), 0.2, 0.8))


def walk_forward(a, b, actual, *, return_weights=False):
    past, forecasts, weights = [], [], []
    for left, right, y in zip(a, b, actual, strict=True):
        w = weight(past)
        weights.append(w)
        forecasts.append(w*left + (1-w)*right)
        past.append((left,right,y))
    return (np.array(forecasts), weights) if return_weights else np.array(forecasts)


def recent_weights(out, games, trained):
    import json
    from .data import load
    weights = {}
    files = sorted(out.glob('????-??-??/forecast.json'))[-WINDOW:]
    forecasts = [json.loads(path.read_text()) for path in files]
    for path, n, k, color in games:
        dates, actual = load(path, n, k)
        results = dict(zip(map(str,dates),actual))
        samples = {}
        with np.load(f'powerball_{color}/predictions.npz') as data:
            for d,a,b,y in zip(data['dates'],data['lstm'],data['transformer'],data['actual']):
                if str(d) <= str(trained):
                    samples[str(d)] = (a,b,y)
        for f in forecasts:
            day, models = f['draw'], f['models']
            if models and day in results and day <= str(trained):
                samples[day] = (models['lstm'][color]['probabilities'],
                                models['transformer'][color]['probabilities'],results[day])
        weights[color] = weight([samples[d] for d in sorted(samples)[-WINDOW:]])
    return weights
