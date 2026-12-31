"""Optional offline evaluation of older draws. Never writes real forecast files."""
import json
from pathlib import Path
import numpy as np
from .data import load
from .ensemble import blend, walk_forward
from .picks import ORDER, distinct_white, distinct_red
from .models import predict
from idaho.run import parse, encode, train, forecast, unique_picks

KINDS=('lstm','transformer','mlp')
START=17  # 16 draws per observation plus its training target
BLOCK=100


def blocks(end):
    for start in range(START,end,BLOCK):
        yield start,min(end,start+BLOCK)


def powerball():
    result={}
    for path,n,k,color,choose in [('history.csv',69,5,'white',distinct_white),
                                  ('powerball_red.csv',26,1,'red',distinct_red)]:
        dates,y=load(path,n,k)
        with np.load(f'powerball_{color}/predictions.npz') as stored:
            end=list(map(str,dates)).index(str(stored['dates'][0]))
        windows=np.lib.stride_tricks.sliding_window_view(y,16,axis=0).swapaxes(1,2)
        parts={kind:[] for kind in KINDS}
        for start,stop in blocks(end):
            for kind in KINDS:
                parts[kind].append(predict(kind,y[:start],windows[start-16:stop-16],k,5,42))
        p={kind:np.concatenate(parts[kind]) for kind in KINDS}
        p['ensemble']=blend(p['lstm'],p['transformer'])
        p['dynamic']=walk_forward(p['lstm'],p['transformer'],y[START:end])
        for i,d in enumerate(dates[START:end]):
            chosen=choose({name:v[i] for name,v in p.items()})
            picks=result.setdefault(str(d),[[] for _ in ORDER])
            for j,name in enumerate(ORDER):
                picks[j].extend(chosen[name])
        print(color,len(result),flush=True)
    return result


def pick3(session,records):
    dates=list(records)
    first=json.loads(Path(f'idaho/{session}/backtest.json').read_text())[0]['draw']
    end=dates.index(first)
    y=encode(records.values())
    past,result=[],{}
    for start,stop in blocks(end):
        # train() excludes the holdout from its training windows and writes no checkpoints.
        p=train(y[:stop],stop-start,None,KINDS)
        for j,(a,b,m) in enumerate(p,start):
            f=forecast(dates[j],(a,b),past)
            f['probs'].append(m.tolist())
            result[dates[j]]=unique_picks(f)
            past.append((a,b,y[j].reshape(3,10)))
    print(session,len(result),flush=True)
    return result


if __name__=='__main__':
    archive=parse(Path('idaho/archive.html').read_text())
    games=[powerball()]+[pick3(s,archive[s]) for s in ('Day','Night')]
    tmp=Path('updates/replay.tmp')
    tmp.write_text(json.dumps(games,allow_nan=False))
    tmp.replace('updates/replay.json')
