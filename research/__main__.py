import argparse
import json
from pathlib import Path
import numpy as np
from . import data, simulation, stats, assistant


def main():
    parser = argparse.ArgumentParser(description="Local lottery research")
    parser.add_argument("csv", nargs="?", type=Path, help="omit for synthetic data")
    parser.add_argument("--out", type=Path, default=Path("results"))
    for name, default in dict(n=49, k=6, window=16, holdout=60, folds=3,
                              epochs=5, trials=1000, seed=42, draws=400).items():
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--model", type=Path)
    a = parser.parse_args()
    if not (0 < a.k < a.n and 0 < a.folds <= a.holdout and a.seed >= 0
            and min(a.epochs, a.trials, a.window, a.draws) > 0):
        parser.error("Check dimensions, counts and seed")
    a.out.mkdir(parents=True, exist_ok=False)
    path = a.csv or a.out/"synthetic.csv"
    if not a.csv:
        data.sample(path, simulation.simulate(np.random.default_rng(a.seed), a.draws, a.n, a.k))
    dates, y = data.load(path, a.n, a.k)
    if len(y) <= a.window+a.holdout:
        parser.error("Need more than window + holdout rows")
    from .backtest import evaluate
    scores, probs = evaluate(y, a.k, a.window, a.holdout, a.folds, a.epochs, a.seed)
    report = dict(source="user CSV" if a.csv else "synthetic", rows=len(y),
                  test_start=str(dates[-a.holdout]), test_end=str(dates[-1]),
                  settings={key:v for key,v in vars(a).items() if type(v) is int},
                  simulated_draws=a.trials*len(y), scores=scores,
                  statistics=stats.analyze(y, a.k, a.trials, a.seed+1))
    np.savez_compressed(a.out/"predictions.npz", dates=np.array(dates[-a.holdout:], dtype=str),
                        actual=y[-a.holdout:], **probs)
    (a.out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(scores, indent=2), flush=True)
    if a.explain or a.model:
        note = assistant.explain(report, a.model)
        (a.out/"interpretation.md").write_text(note+"\n")
        print(note)


if __name__ == "__main__":
    main()
