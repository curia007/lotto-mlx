import csv, fcntl, json, os, re, subprocess, sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
from research.ensemble import weight

ROOT = Path(__file__).resolve().parent
MT = ZoneInfo('America/Boise')
URL = 'https://www.idaholottery.com/drawgame/history/pick-3'
HOURS = {'Day':13,'Night':19}
NAMES = ['LSTM','Transformer','50/50','Dynamic','MLP']
DAY = timedelta(days=1)


def parse(text):
    rows = {s:{} for s in HOURS}
    for d,s,cell in re.findall(r'<td>([\d-]+) (Day|Night)</td>\s*<td class="winning-numbers">(.*?)</td>',text,re.S):
        if d >= '2025-01-01':
            number = ''.join(re.findall(r'>([0-9])<',cell))
            if len(number)!=3:
                raise ValueError(d)
            rows[s].setdefault(d,set()).add(number)
    # Cross-checked against Lottery Post's 2026 Idaho calendar.
    for d,pair in {'2026-10-10':'023 308','2026-10-11':'277 753','2026-10-12':'832 177',
                   '2026-11-09':'470 001','2026-11-10':'541 537'}.items():
        for s,value in zip(HOURS,pair.split()):
            if not rows[s].get(d) or len(rows[s][d])>1:
                rows[s][d]={value}
    for s,records in rows.items():
        clean={}
        for i,(d,values) in enumerate(sorted(records.items())):
            if len(values)!=1 or d!=str(date(2025,1,1)+i*DAY):
                raise ValueError(f'Gap or conflict near {d} {s}')
            clean[d]=next(iter(values))
        if len(clean)<150:
            raise ValueError('Archive incomplete')
        rows[s]=clean
    return rows


def encode(values):
    return np.eye(10,dtype=np.float32)[[[int(x) for x in v] for v in values]].reshape(-1,30)


def train(y,holdout,folder,kinds=('lstm','transformer')):
    from .mlp import DigitMLP
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from research.models import Predictor
    def loss(model,x,target):
        return nn.losses.cross_entropy(model(x).reshape(-1,10),target.reshape(-1,10),reduction='mean')
    windows=np.lib.stride_tricks.sliding_window_view(y,16,axis=0).swapaxes(1,2).copy()
    cut=len(y)-holdout-16
    x,t=mx.array(windows[:cut]),mx.array(y[16:16+cut])
    outputs=[]
    for kind in kinds:
        mx.random.seed(42)
        rng=np.random.default_rng(42)
        model=DigitMLP() if kind=="mlp" else Predictor(kind,30,16)
        opt=optim.Adam(.002)
        step=nn.value_and_grad(model,loss)
        for _ in range(5):
            for batch in np.array_split(rng.permutation(cut),int(np.ceil(cut/32))):
                idx=mx.array(batch.astype('int32'))
                _,grad=step(model,x[idx],t[idx])
                opt.update(model,grad)
                mx.eval(model.parameters(),opt.state)
        model.eval()
        if not holdout:
            model.save_weights(str(folder/f'{kind}.safetensors'))
        logits=model(mx.array(windows[cut:cut+(holdout or 1)])).reshape(-1,3,10)
        p=np.array(mx.softmax(logits,axis=-1)).astype(float)
        if not np.allclose(p.sum(-1),1,atol=1e-5):
            raise ValueError('Invalid digit probabilities')
        outputs.append(p)
    return np.stack(outputs,axis=1)


def forecast(d,base,past):
    w=np.array([weight([(a[i],b[i],y[i]) for a,b,y in past[-20:]]) for i in range(3)])
    a,b=base
    probs=np.stack([a,b,(a+b)/2,w[:,None]*a+(1-w[:,None])*b])
    return dict(draw=d,weights=w.tolist(),probs=probs.tolist())


def unique_picks(f):
    # Reserve all existing choices before assigning replacements.
    p = np.asarray(f['probs'])
    picks = [''.join(map(str,row)) for row in p.argmax(-1)]
    reserved = set(picks)
    for i, pick in enumerate(picks):
        if pick in picks[:i]:
            joint = np.einsum('i,j,k->ijk', *p[i]).ravel()
            joint[[int(v) for v in reserved]] = -1
            picks[i] = f'{joint.argmax():03d}'
            reserved.add(picks[i])
    if len(set(picks)) != len(NAMES):
        raise ValueError('Expected five distinct picks')
    return picks


def score(f,actual):
    p=np.array(f['probs'])
    picks=[''.join(map(str,row)) for row in p.argmax(-1)]
    if 'selected' in f:
        picks=f['selected']
    result=dict(draw=f['draw'],actual=actual,picks=picks,weights=f['weights'])
    if actual is not None:
        y=encode([actual]).reshape(3,10)
        result.update(hits=[sum(a==b for a,b in zip(v,actual)) for v in picks],
                      brier=((p-y)**2).mean((1,2)).tolist())
    return result


def write(path,text):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def process(s,records):
    folder=ROOT/s
    folder.mkdir(exist_ok=True)
    dates=list(records)
    y=encode(records.values())
    back=folder/'backtest.json'
    if not back.exists():
        base=train(y,60,folder)
        past,tests=[],[]
        for d,p,t in zip(dates[-60:],base,y[-60:]):
            tests.append(forecast(d,p,past))
            past.append((*p,t.reshape(3,10)))
        write(back,json.dumps(tests))
    tests=json.loads(back.read_text())
    cache=folder/'mlp_holdout.json'
    if not cache.exists():
        # Freeze the same split even when history has since grown.
        stop=dates.index(tests[-1]['draw'])+1
        held=train(y[:stop],len(tests),folder,('mlp',))[:,0]
        write(cache,json.dumps(dict(zip(dates[stop-len(tests):stop],held.tolist()))))
    held=json.loads(cache.read_text())
    for test in tests:
        test['probs'].append(held[test['draw']])
        test["selected"]=unique_picks(test)
    end=date.fromisoformat(dates[-1])
    dest=folder/str(end)
    if not (dest/'trained.json').exists():
        dest.mkdir(exist_ok=True)
        base=train(y,0,dest)[0]
        write(dest/'trained.json',json.dumps(base.tolist()))
    mlp=dest/'mlp.json'
    if not mlp.exists() or not (dest/'mlp.safetensors').exists():
        from .mlp import infer
        fitted=train(y,0,dest,('mlp',))[0,0]
        restored=infer(dest/'mlp.safetensors',y)
        np.testing.assert_allclose(fitted,restored,atol=1e-6)
        write(mlp,json.dumps(dict(trained_through=str(end),draws=len(y),epochs=5,
                                  window=16,probabilities=restored.tolist())))
    from research.model_folders import publish_idaho
    publish_idaho(s, dest)
    digit_probs=json.loads(mlp.read_text())['probabilities']
    live=[]
    target=end+DAY
    path=dest/'forecast.json'
    for saved in sorted(folder.glob('????-??-??/forecast.json')):
        # Preserve the original pre-MLP forecast and selection as an audit record.
        revised=saved.with_name('forecast_mlp.json')
        f=json.loads((revised if revised.exists() else saved).read_text())
        if 'frequency_pick' in f or len(set(f['selected']))!=5:
            raise ValueError(f'Invalid active forecast in {saved.parent}')
        live.append(f)
    if not path.exists():
        past=[(*np.array(f['probs'][:2]),encode([records[f['draw']]]).reshape(3,10))
              for f in tests+live if f['draw'] in records]
        f=forecast(str(target),np.array(json.loads((dest/'trained.json').read_text())),past)
        f['probs'].append(digit_probs)
        f['selected']=unique_picks(f)
        now=datetime.now(MT)
        if now<datetime.combine(target,time(HOURS[s],59),MT):
            f['created']=now.isoformat()
            write(path,json.dumps(f))
            live.append(f)
    print(s,len(dates),dates[-1],records[dates[-1]],'forecasts',len(live),flush=True)
    return dict(test=[score(f,records[f['draw']]) for f in tests],
                live=[score(f,records.get(f['draw'])) for f in live],
                results=list(records.items())[-12:][::-1])


def publish(rows):
    import io
    data={s:process(s,rows[s]) for s in HOURS}
    for name,header in [('history',['Date','Session','D1','D2','D3']),
                        ('predictions',['Date','Session','Model','Pick','Actual','PositionMatches','Exact','Brier'])]:
        stream=io.StringIO()
        writer=csv.writer(stream)
        writer.writerow(header)
        for s in HOURS:
            if name=='history':
                writer.writerows([d,s,*v] for d,v in rows[s].items())
            else:
                for r in data[s]['live']:
                    for i,m in enumerate(NAMES[:len(r["picks"])]):
                        v=r['actual']
                        writer.writerow([r['draw'],s,m,r['picks'][i],v,r['hits'][i] if v else '',
                                         int(v==r['picks'][i]) if v else '',r['brier'][i] if v else ''])
        write(ROOT/(name+'.csv'),stream.getvalue())
    template=ROOT/'template.html'
    if template.exists():
        write(ROOT/'Idaho.html',template.read_text().replace('__DATA__',json.dumps(data,allow_nan=False)))


    from research.overview import publish as overview
    overview("Idaho", data)


def main():
    lock=(ROOT/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    archive=ROOT/'archive.html'
    rows=parse(archive.read_text())
    if '--local' not in sys.argv:
        now=datetime.now(MT)
        if (ROOT/'Idaho.html').exists() and all(max(rows[s])>=str((now-timedelta(hours=h,minutes=59)).date()) for s,h in HOURS.items()):
            return
        text=subprocess.check_output(['/usr/bin/curl','-fsSL','--retry','2','--max-time','60',URL]).decode()
        fresh=parse(text)
        for s,h in HOURS.items():
            if not rows[s].items()<=fresh[s].items() or max(fresh[s])>str((now-timedelta(hours=h,minutes=59)).date()):
                raise ValueError('Archive changed, stale or future draw')
        if fresh==rows and (ROOT/'Idaho.html').exists():
            print(now,'Waiting for publication')
            return
        rows=fresh
    publish(rows)
    if "--local" not in sys.argv:
        write(archive,text)


if __name__=='__main__':
    main()
