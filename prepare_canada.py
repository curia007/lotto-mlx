import csv
from datetime import date, timedelta
from pathlib import Path
from research.data import load

rows = {}
for source in ("sources/canada.csv", "sources/december.csv"):
    with open(source, encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        if next(reader) != "Date Num1 Num2 Num3 Num4 Num5 Num6 Bonus".split():
            raise ValueError(source)
        for day, *values in reader:
            d = date.fromisoformat(day)
            nums = list(map(int, values))
            if len(nums)!=7 or len(set(nums))!=7 or not 1<=min(nums)<=max(nums)<=49:
                raise ValueError(day)
            record = sorted(nums[:6]), nums[-1]
            if rows.setdefault(d, record) != record:
                raise ValueError(f"Conflicting draws on {day}")

first = date(1982,6,12)
expected = {first+timedelta(days=i) for i in range((max(rows)-first).days+1)
            if i%7==0 or (i%7==4 and first+timedelta(days=i)>=date(1985,9,11))}
if expected != rows.keys():
    raise ValueError(sorted(expected.symmetric_difference(rows))[:10])
path = Path("canada649/history.csv")
with path.open("x", newline="") as out:
    writer = csv.writer(out)
    writer.writerow("Date N1 N2 N3 N4 N5 N6".split())
    for day in sorted(rows):
        writer.writerow([day, *rows[day][0]])
dates, y = load(path,49,6)
print(y.shape, dates[0], dates[-1])
