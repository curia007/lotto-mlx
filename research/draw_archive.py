"""Lookup data for the assistant, isolated from live and holdout metrics."""
import csv
import re
from pathlib import Path
from .picks import ORDER

ROOT=Path(__file__).resolve().parents[1]


def power_results():
    with (ROOT/'sources/ny.csv').open(encoding='utf-8-sig') as stream:
        return {row['draw_date'][:10]:list(map(int,row['winning_numbers'].split()))
                for row in csv.DictReader(stream)}


def idaho_results(session):
    # Use validated digits for modeled dates and only unambiguous older results.
    results={}
    raw=(ROOT/'idaho/archive.html').read_text()
    pattern=r'<td>([\d-]+) '+session+r'</td>\s*<td class="winning-numbers">(.*?)</td>'
    for d,cell in re.findall(pattern,raw,re.S):
        if d<'2025-01-01':
            number=''.join(re.findall(r'>([0-9])<',cell))
            if len(number)==3:
                results[d]=number if results.get(d,number)==number else None
    with (ROOT/'idaho/history.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['Session']==session:
                results[row['Date']]=row['D1']+row['D2']+row['D3']
    return {d:v for d,v in results.items() if v is not None}


def lookup(game,data):
    pb=game=='Powerball'
    actual=power_results() if pb else idaho_results(game.split()[-1])
    forecasts={}
    for mode in ('test','live'):
        rows=data[mode]+(data['pending'] if pb and mode=='live' else [])
        for row in rows:
            d=row['draw']
            if pb:
                if mode=='test':
                    pick=row['selection']
                else:
                    pick=[*map(int,row['white'].split()),int(row['red'])]
                if d not in forecasts or forecasts[d][0]!=mode:
                    forecasts[d]=[mode,[None]*len(ORDER)]
                forecasts[d][1][ORDER.index(row['model'])]=pick
            else:
                forecasts[d]=[mode,row['picks']]
    return dict(actual=actual,forecasts=forecasts)
