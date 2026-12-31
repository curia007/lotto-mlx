"""Build the local three-game overview from the same records as the detail pages."""
import fcntl
from .draw_archive import lookup
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
MT = ZoneInfo('America/Boise')
KEYS = ('lstm','transformer','ensemble','dynamic','mlp')
LABELS = ('LSTM','Transformer','Fixed 50/50','Dynamic','MLP')
GAMES = ('Powerball','Idaho Pick 3 Day','Idaho Pick 3 Night')


def metrics(rows, idx, power):
    if power:
        a = [r for r in rows if r['model']==KEYS[idx]]
        hits = [int(r['white_matches'])/5 for r in a]
        extra = [int(r['red_hit']) for r in a]
    else:
        hits = [r['hits'][idx]/3 for r in rows if r['actual']]
        extra = [int(r['hits'][idx]==3) for r in rows if r['actual']]
    if not hits:
        return ['—','—']
    return [f'{mean(hits):.1%}', f'{mean(extra):.1%}' if power else str(sum(extra))]


def series(rows, power):
    # Only include results known at the selected draw.
    by_day = {}
    for r in rows:
        if power:
            by_day.setdefault(r['draw'], {})[r['model']] = (int(r['white_matches']), int(r['red_hit']))
        elif r['actual']:
            by_day[r['draw']] = {key:(h,int(h==3)) for key,h in zip(KEYS,r['hits'],strict=True)}
    history = []
    total = {key:[0,0] for key in KEYS}
    for n,(day,results) in enumerate(sorted(by_day.items()),1):
        values=[]
        for key in KEYS:
            a,b = results[key]
            total[key][0] += a
            total[key][1] += b
            values.append([total[key][0]/(n*(5 if power else 3)),
                           total[key][1]/n if power else total[key][1]])
        history.append(dict(draw=day,values=values))
    return history


def summary(game, data):
    power = game == GAMES[0]
    if power:
        day,*nums = data['draws'][-1]
        result = '  '.join(map(str,nums[:-1]))+' + '+str(nums[-1])
        pending = {r['model']:r for r in data['pending']}
    else:
        day,result = data['results'][0]
        pending = [r for r in data['live'] if not r['actual']]
    target = (next(iter(pending.values())) if power else pending[-1])['draw'] if pending else None
    models=[]
    for i,key in enumerate(KEYS):
        pick=[]
        if pending:
            if power and key in pending:
                pick=pending[key]['white'].split()+[pending[key]['red']]
            elif not power:
                pick=list(pending[-1]['picks'][i])
        times=[]
        if key not in ('ensemble','dynamic'):
            for prefix in (['white_','red_'] if power else ['']):
                file=ROOT/'Models'/game/(prefix+key+'.safetensors')
                trained=file.resolve(strict=True).parent.name
                stamp=datetime.fromtimestamp(file.stat().st_mtime,MT)
                times.append([stamp.strftime('%b %d, %Y · %H:%M:%S'),trained])
        models.append(dict(name=LABELS[i],pick=pick,times=times,
                           **{mode:metrics(data[mode],i,power) for mode in ('live','test')}))
    counts={mode:len({r['draw'] for r in data[mode] if power or r['actual']}) for mode in ('live','test')}
    history={mode:series(data[mode],power) for mode in counts}
    return dict(archive=lookup(game,data),history=history,game=game,day=day,result=result,target=target,models=models,counts=counts)


def publish(source, data):
    store=ROOT/'updates'
    with (store/'overview.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        cache=store/'overview.json'
        games=json.loads(cache.read_text()) if cache.exists() else {}
        if source=='Powerball':
            games[source]=summary(source,data)
        else:
            for session in ('Day','Night'):
                name='Idaho Pick 3 '+session
                games[name]=summary(name,data[session])
        tmp=store/'overview.tmp'
        tmp.write_text(json.dumps(games))
        tmp.replace(cache)
        if all(g in games for g in GAMES):
            template=(ROOT/'research/overview.html').read_text()
            template=template.replace('__ASK_JS__',(ROOT/'research/date_lookup.js').read_text()+'\n'+(ROOT/'research/ask.js').read_text())
            replay=store/'replay.json'
            if replay.exists():
                for game,older in zip(GAMES,json.loads(replay.read_text()),strict=True):
                    if 'archive' not in games[game]:
                        continue
                    archive=games[game]['archive']
                    for d,picks in older.items():
                        if d in archive['actual']:
                            archive['forecasts'].setdefault(d,['replay',picks])
            payload=json.dumps([games[g] for g in GAMES]).replace('<',r'\u003c')
            tmp.write_text(template.replace('__GAMES__',payload))
            tmp.replace(ROOT/'Dashboard.html')
