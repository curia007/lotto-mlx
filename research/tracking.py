import csv
import json
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo
import numpy as np
from .data import load
from .picks import assign, ORDER
from .ensemble import combine, recent_weights

EAST = ZoneInfo("America/New_York")


def next_draw(day):
    day += timedelta(days=1)
    while day.weekday() not in (0, 2, 5):
        day += timedelta(days=1)
    return day


def record(folder, games):
    from .models import Predictor, probabilities
    trained = date.fromisoformat(folder.name)
    target = next_draw(trained)
    cutoff = datetime.combine(target, time(22, 59), EAST)
    models = {name: {} for name in ("lstm", "transformer", "mlp")}
    for path, n, k, color in games:
        dates, y = load(path, n, k)
        if dates[-1] != trained:
            raise ValueError("History and checkpoint dates differ")
        for name, balls in models.items():
            model = Predictor(name, n, 16)
            model.load_weights(str(folder/f"{color}_{name}.safetensors"))
            model.eval()
            p = probabilities(model, y[None, -16:], k)[0]
            if not np.isfinite(p).all() or not np.isclose(p.sum(), k):
                raise ValueError("Invalid probabilities")
            balls[color] = dict(picks=sorted((np.argsort(-p, kind="stable")[:k]+1).tolist()),
                                probabilities=p.tolist())
    models["ensemble"] = combine(models)
    weights = recent_weights(folder.parent, games, trained)
    models["dynamic"] = combine(models, weights)
    models = {n:models[n] for n in ORDER}
    assign(models)
    now = datetime.now(EAST)
    if now >= cutoff:
        models = {}
    payload = dict(dynamic_lstm_weights=weights, created=now.isoformat(), trained_through=str(trained),
                   draw=str(target), models=models)
    tmp = folder/"forecast.tmp"
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(folder/"forecast.json")


def export(out, games):
    actual = {}
    for path, n, k, color in games:
        dates, y = load(path, n, k)
        for d, row in zip(dates, y):
            actual.setdefault(str(d), {})[color] = row
    rows, totals = [], {}
    for path in sorted(out.glob("????-??-??/forecast.json")):
        f = json.loads(path.read_text())
        day = f["draw"]
        result = actual.get(day)
        for name, balls in f["models"].items():
            white = balls["white"]["picks"]
            red = balls["red"]["picks"][0]
            row = [day, name, f.get("timestamps", {}).get(name, f["created"]), f["trained_through"], " ".join(map(str,white)), red]
            total = totals.setdefault(name, np.zeros(5))
            if result is None:
                rows.append(row + ["pending"] + [""]*7)
                continue
            w = (np.flatnonzero(result["white"])+1).tolist()
            r = int(result["red"].argmax()+1)
            hits, hit = len(set(w)&set(white)), int(red == r)
            scores = [float(np.mean((result[c]-np.array(balls[c]["probabilities"]))**2))
                      for c in ("white","red")]
            jackpot = int(hits == 5 and hit)
            total += [hits, hit, jackpot, *scores]
            rows.append(row + ["scored"," ".join(map(str,w)),r,hits,hit,jackpot,*scores])
    summary = []
    for name, total in totals.items():
        count = sum(row[1]==name and row[6]=="scored" for row in rows)
        means = total/count if count else [""]*5
        summary.append([name,count,*means[:2],int(total[2]),*means[3:]])
    for filename, header, values in [
        ("predictions","draw model created trained_through white red status actual_white actual_red white_matches red_hit all_six white_brier red_brier",rows),
        ("accuracy","model scored_draws avg_white_matches red_hit_rate all_six_count mean_white_brier mean_red_brier",summary)]:
        tmp = out/(filename+".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header.split())
            writer.writerows(values)
        tmp.replace(out/(filename+".csv"))


def refresh(out, games):
    folder = (out/"latest").resolve()
    if (folder/"tracking.complete").exists():
        return
    if not (folder/"forecast.json").exists():
        record(folder, games)
    export(out, games)
    (folder/"tracking.complete").touch()
