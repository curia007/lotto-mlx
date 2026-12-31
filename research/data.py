import csv
from datetime import date, timedelta
import numpy as np


def load(path, n, k):
    dates, rows = [], []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = ["Date"] + [f"N{i+1}" for i in range(k)]
        if next(reader, None) != header:
            raise ValueError("Expected " + ",".join(header))
        for line, row in enumerate(reader, 2):
            try:
                d = date.fromisoformat(row[0])
                balls = list(map(int, row[1:]))
                if (len(balls) != k or len(set(balls)) != k or
                        min(balls) < 1 or max(balls) > n or
                        (dates and d <= dates[-1])):
                    raise ValueError
            except (IndexError, ValueError):
                raise ValueError(f"Invalid draw or date order at line {line}") from None
            dates.append(d)
            rows.append(balls)
    y = np.zeros((len(rows), n), dtype=np.float32)
    if rows:
        np.put_along_axis(y, np.array(rows)-1, 1, axis=1)
    return dates, y


def sample(path, y):
    with open(path, "x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Date"] + [f"N{i+1}" for i in range(int(y[0].sum()))])
        for i, row in enumerate(y):
            writer.writerow([date(2020, 1, 1)+timedelta(days=i), *(np.flatnonzero(row)+1)])
