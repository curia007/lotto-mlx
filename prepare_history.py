import csv
from datetime import date, timedelta
from research.data import load

first = date(2015,10,7)
draws = {}
with open("sources/ny.csv", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        day = date.fromisoformat(row["draw_date"][:10])
        if day < first:
            continue
        *white, red = map(int, row["winning_numbers"].split())
        if (len(white)!=5 or len(set(white))!=5 or not 1<=min(white)<=max(white)<=69
                or not 1<=red<=26 or day in draws):
            raise ValueError(day)
        draws[day] = sorted(white), [red]

expected = set()
day = first
while day <= max(draws):
    if day.weekday() in (2,5) or (day.weekday()==0 and day>=date(2021,8,23)):
        expected.add(day)
    day += timedelta(days=1)
if expected != draws.keys():
    raise ValueError(sorted(expected.symmetric_difference(draws)))
for i,(path,n,k) in enumerate([("history.csv",69,5),("powerball_red.csv",26,1)]):
    with open(path,"x",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Date"]+[f"N{j+1}" for j in range(k)])
        for d in sorted(draws):
            writer.writerow([d,*draws[d][i]])
    dates,y = load(path,n,k)
    print(path, y.shape, dates[0],dates[-1])
