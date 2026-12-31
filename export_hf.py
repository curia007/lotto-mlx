"""Rebuild the local Hugging Face inference snapshot from current checkpoints."""
import json,sys,ast,shutil
from pathlib import Path
import numpy as np
from research.data import load
from idaho.run import parse,encode,forecast
from huggingface_hub import ModelCard

ROOT=Path(__file__).resolve().parent
folder=ROOT/'Models/lotto-mlx'
sys.path.insert(0,str(folder))


def read(path):
    return json.loads(path.read_text())


def export():
    # Bundle the same network and selection definitions as the project.
    code='import numpy as np\nimport mlx.core as mx\nimport mlx.nn as nn\nNAMES=range(5)\n'
    for path,names in [('research/models.py',['Predictor','probabilities']),
                       ('idaho/mlp.py',['DigitMLP']),('idaho/run.py',['unique_picks'])]:
        text=(ROOT/path).read_text()
        for node in ast.parse(text).body:
            if getattr(node,'name',None) in names:
                code+='\n'+ast.get_source_segment(text,node)+'\n'
    (folder/'networks.py').write_text(code)
    shutil.copyfile(ROOT/'research/picks.py',folder/'picks.py')
    from lotto_mlx import LottoMLX
    pb=(ROOT/'updates/latest').resolve()
    original=read(pb/'forecast.json')
    weights={'powerball':original['dynamic_lstm_weights']}
    through={'powerball':pb.name}
    dates,y=load(ROOT/'history.csv',69,5)
    red_dates,r=load(ROOT/'powerball_red.csv',26,1)
    assert dates==red_dates and str(dates[-1])==pb.name
    inputs={'powerball':[(np.flatnonzero(a)+1).tolist()+[int(b.argmax()+1)]
                          for a,b in zip(y[-16:],r[-16:])]}
    sources={'white':pb,'red':pb}
    archive=parse((ROOT/'idaho/archive.html').read_text())
    references={}
    for s,records in archive.items():
        key=s.lower()
        parent=ROOT/'idaho'/s
        dest=(parent/'latest').resolve()
        assert dest.name==max(records)
        through[key]=dest.name
        sources[key]=dest
        inputs[key]=list(records.values())[-16:]
        past=read(parent/'backtest.json')+[read(p) for p in sorted(parent.glob('????-??-??/forecast.json'))]
        samples=[(*np.array(f['probs'][:2]),encode([records[f['draw']]]).reshape(3,10))
                 for f in past if f['draw'] in records]
        reference=forecast('',np.array(read(dest/'trained.json')),samples)
        reference['probs'].append(read(dest/'mlp.json')['probabilities'])
        for filename in ['forecast.json','forecast_mlp.json']:
            if (dest/filename).exists():
                reference=read(dest/filename)
        weights[key]=reference['weights']
        references[key]=reference
    config=dict(model_type='lotto_mlx',architectures=['LottoMLX'],window=16,
                through=through,weights=weights,format_version=1)
    model=LottoMLX(config)
    for name,net in model.networks.items():
        group,kind=name.split('_')
        file=(kind if group in ('day','night') else name)+'.safetensors'
        net.load_weights(str(sources[group]/file))
    model.save_pretrained(folder)
    (folder/'example_inputs.json').write_text(json.dumps(inputs,indent=2))
    restored=LottoMLX.from_pretrained(str(folder),local_files_only=True)
    predictions=restored.powerball(inputs['powerball'])
    for name,balls in original['models'].items():
        for color in ('white','red'):
            a,b=predictions[name][color],balls[color]
            np.testing.assert_allclose(a['probabilities'],b['probabilities'],atol=1e-6)
            assert a['picks']==b['picks']
    for s,ref in references.items():
        actual=restored.pick3(s,inputs[s])
        np.testing.assert_allclose([v['probabilities'] for v in actual.values()],ref['probs'],atol=1e-6)
        if 'selected' in ref:
            assert [v['pick'] for v in actual.values()]==ref['selected']
    print('Verified',len(restored.networks),'networks',through)
    print(ModelCard.load(folder/'README.md').data.library_name)
    from zipfile import ZipFile, ZIP_DEFLATED
    with ZipFile(folder.with_suffix('.zip'),'w',ZIP_DEFLATED) as bundle:
        for name in ('README.md','config.json','example.py','example_inputs.json','lotto_mlx.py',
                     'model.safetensors','networks.py','picks.py','requirements.txt'):
            bundle.write(folder/name,folder.name+'/'+name)


if __name__=='__main__':
    export()
