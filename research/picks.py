import numpy as np

ORDER = ('lstm','transformer','ensemble','dynamic','mlp')


def distinct_white(probabilities):
    """Maximize total model probability across 25 disjoint slots."""
    scores = np.asarray([probabilities[name] for name in ORDER], dtype=float)
    if scores.shape != (5,69) or not np.isfinite(scores).all():
        raise ValueError("Expected five finite white-ball probability vectors")
    # Rectangular Hungarian assignment. Each model has five identical rows.
    # Index zero is the temporary root for each augmenting path.
    cost = 1 - np.repeat(scores, 5, axis=0)
    rows, cols = cost.shape
    u, v = np.zeros(rows+1), np.zeros(cols+1)
    owner, prev = np.zeros(cols+1, int), np.zeros(cols+1, int)
    for row in range(1, rows+1):
        owner[0] = row
        col = 0
        seen = np.zeros(cols+1, bool)
        slack = np.full(cols+1, np.inf)
        while owner[col]:
            seen[col] = True
            i = owner[col]
            free = np.flatnonzero(~seen)
            reduced = cost[i-1, free-1] - u[i] - v[free]
            better = reduced < slack[free]
            slack[free[better]] = reduced[better]
            prev[free[better]] = col
            col = free[np.argmin(slack[free])]
            delta = slack[col]
            u[owner[seen]] += delta
            v[seen] -= delta
            slack[free] -= delta
        while col:
            owner[col] = owner[prev[col]]
            col = prev[col]
    result = {name: [] for name in ORDER}
    for ball, row in enumerate(owner[1:], 1):
        if row:
            result[ORDER[(row-1)//5]].append(ball)
    if any(len(picks) != 5 for picks in result.values()):
        raise ValueError("Incomplete white-ball assignment")
    return result


def distinct_red(probabilities):
    ranked = {}
    for name in ORDER:
        p = np.asarray(probabilities[name], dtype=float)
        if p.shape != (26,) or not np.isfinite(p).all():
            raise ValueError(f'Invalid red probabilities for {name}')
        ranked[name] = [(i,) for i in np.argsort(-p, kind='stable').tolist()]
    return _allocate(ranked)


def _allocate(ranked):
    initial = {n:tuple(sorted(r[0])) for n,r in ranked.items()}
    reserved = set(initial.values())
    used = set()
    result = {}
    for name, choice in initial.items():
        if choice in used:
            choice = next(t for c in ranked[name] if (t:=tuple(sorted(c))) not in reserved)
            reserved.add(choice)
        used.add(choice)
        result[name] = [i+1 for i in choice]
    return result


def assign(models):
    for color, select in [('white', distinct_white), ('red', distinct_red)]:
        selected = select({n:m[color]['probabilities'] for n,m in models.items()})
        for name, pick in selected.items():
            balls = models[name][color]
            if pick != balls['picks']:
                balls.setdefault('original_picks', balls['picks'])
                balls['picks'] = pick
