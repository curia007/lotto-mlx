"""Install MLP alongside an existing trained Powerball snapshot."""
import json
import fcntl
from pathlib import Path
from datetime import datetime, date, time
import numpy as np
from .data import load
from .backtest import evaluate
from .models import Predictor, probabilities, predict
from .tracking import export, EAST
from update_powerball import GAMES


def install():
    out=Path('updates')
    lock=(out/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    folder=(out/'latest').resolve()
    path=folder/'forecast.json'
    f=json.loads(path.read_text())
    balls={}
    for csv,n,k,color in GAMES:
        dates,y=load(csv,n,k)
        assert str(dates[-1])==folder.name
        root=Path('powerball_'+color)
        with np.load(root/'predictions.npz') as data:
            days=data['dates']
            end=dates.index(date.fromisoformat(str(days[-1])))+1
            np.testing.assert_array_equal(data['actual'],y[end-len(days):end])
            np.testing.assert_array_equal(days,np.array(dates[end-len(days):end],dtype=str))
        scores,ps=evaluate(y[:end],k,16,len(days),3,5,42,kinds=('mlp',))
        print(color,scores['mlp'],flush=True)
        np.savez_compressed(root/'mlp_holdout.npz',dates=days,mlp=ps['mlp'])
        checkpoint=folder/f'{color}_mlp.safetensors'
        fitted=predict('mlp',y,y[None,-16:],k,5,42,checkpoint=checkpoint)
        model=Predictor('mlp',n,16)
        model.load_weights(str(checkpoint))
        model.eval()
        p=probabilities(model,y[None,-16:],k)
        np.testing.assert_allclose(fitted,p,atol=1e-6)
        np.testing.assert_allclose(p.sum(),k)
        balls[color]=dict(picks=sorted((np.argsort(-p[0],kind='stable')[:k]+1).tolist()),
                          probabilities=p[0].tolist())
    now=datetime.now(EAST)
    if 'mlp' not in f['models'] and now<datetime.combine(date.fromisoformat(f['draw']),time(22,59),EAST):
        f['models']['mlp']=balls
        f.setdefault('timestamps',{})['mlp']=now.isoformat()
        tmp=folder/'forecast.tmp'
        tmp.write_text(json.dumps(f,indent=2,allow_nan=False))
        tmp.replace(path)
    export(out,GAMES)


if __name__=='__main__':
    install()
