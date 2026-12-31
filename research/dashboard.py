import csv
import json
from pathlib import Path
import numpy as np
from .picks import distinct_white, distinct_red
from .ensemble import blend, walk_forward


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def historical():
    scores = {}
    for color, k in [('white',5), ('red',1)]:
        with np.load(f'powerball_{color}/predictions.npz') as data:
            models = {name: data[name] for name in ('lstm','transformer')}
            models['ensemble'] = blend(models['lstm'], models['transformer'])
            models['dynamic'], weights = walk_forward(
                models['lstm'], models['transformer'], data['actual'], return_weights=True)
            with np.load(f'powerball_{color}/mlp_holdout.npz') as mlp:
                np.testing.assert_array_equal(data['dates'], mlp['dates'])
                models['mlp'] = mlp['mlp']
            select = distinct_white if color == 'white' else distinct_red
            choices = {d:select({name:p[i] for name,p in models.items()})
                           for i,d in enumerate(data['dates'])}
            for name, predictions in models.items():
                for d,p,y,w in zip(data['dates'],predictions,data['actual'],weights,strict=True):
                    row = scores.setdefault((str(d),name),dict(draw=str(d),model=name))
                    if name == 'dynamic':
                        row.setdefault('weights', {})[color] = w
                    row[color+'_brier'] = float(np.mean((p-y)**2))
                    row.setdefault('selection',[]).extend(choices[d][name])
                    picks = np.array(choices[d][name])-1
                    row['white_matches' if k==5 else 'red_hit'] = int(y[picks].sum())
    return [scores[key] for key in sorted(scores)]


def render():
    white, red = rows('history.csv'), rows('powerball_red.csv')
    if white[-1]['Date'] != red[-1]['Date']:
        raise ValueError('Draw dates differ')
    draws = [[w['Date'],*[int(w[f'N{i}']) for i in range(1,6)],int(r['N1'])]
             for w,r in zip(white[-10:],red[-10:],strict=True)]
    forecasts = rows('updates/predictions.csv')
    for row in forecasts:
        if row['model'] == 'dynamic':
            saved = json.loads((Path('updates')/row['trained_through']/'forecast.json').read_text())
            if saved['draw'] != row['draw']:
                raise ValueError('Forecast date mismatch')
            row['weights'] = saved['dynamic_lstm_weights']
    weights = json.loads(Path("updates/latest/forecast.json").read_text())["dynamic_lstm_weights"]
    payload = dict(weights=weights, draws=draws, live=[r for r in forecasts if r['status']=='scored'],
                   pending=[r for r in forecasts if r['status']=='pending'], test=historical())
    template = Path('research/dashboard.html').read_text()
    tmp = Path('updates/dashboard.tmp')
    tmp.write_text(template.replace('__PAYLOAD__',json.dumps(payload,allow_nan=False).replace('<',r'\u003c')))
    tmp.replace('Powerball.html')
    from .overview import publish
    publish("Powerball", payload)


if __name__ == '__main__':
    render()
