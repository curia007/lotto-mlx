"""Hugging Face Hub adapter for the twelve MLX draw predictors."""
import json
from pathlib import Path
import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from huggingface_hub import ModelHubMixin, hf_hub_download
from networks import Predictor, DigitMLP, probabilities, unique_picks
from picks import assign

KINDS = ('lstm','transformer','mlp')
GROUPS = {'white':69,'red':26,'day':30,'night':30}


class LottoMLX(ModelHubMixin, library_name='mlx', tags=['mlx','time-series']):
    def __init__(self, config: dict):
        self.config = config
        self.networks = {}
        for group,n in GROUPS.items():
            for kind in KINDS:
                model = DigitMLP() if n==30 and kind=='mlp' else Predictor(kind,n,16)
                model.eval()
                self.networks[group+'_'+kind] = model

    def _save_pretrained(self, save_directory):
        folder=Path(save_directory)
        params={name+'.'+k:v for name,model in self.networks.items()
                for k,v in tree_flatten(model.parameters())}
        mx.save_safetensors(str(folder/'model.safetensors'),params)
        (folder/'config.json').write_text(json.dumps(self.config,indent=2))

    @classmethod
    def _from_pretrained(cls, *, model_id, revision, cache_dir, force_download,
                         local_files_only, token, **kwargs):
        def locate(filename):
            if Path(model_id).is_dir():
                return Path(model_id)/filename
            return Path(hf_hub_download(repo_id=model_id,filename=filename,
                revision=revision,cache_dir=cache_dir,force_download=force_download,
                local_files_only=local_files_only,token=token))
        config=json.loads(locate('config.json').read_text())
        bundled=config.get('model_type')=='qwen3'
        if bundled:
            config=json.loads(locate('forecast/params.json').read_text())
        obj=cls(config)
        weights=mx.load(str(locate('forecast/weights.safetensors' if bundled else 'model.safetensors')))
        for name,model in obj.networks.items():
            prefix=name+'.'
            model.load_weights([(k[len(prefix):],v) for k,v in weights.items()
                                if k.startswith(prefix)],strict=True)
            model.eval()
        return obj

    def powerball(self, draws, weights=None):
        """Oldest first. Each row contains five distinct white balls then red."""
        rows=np.asarray(draws)
        if rows.ndim!=2 or rows.shape[1]!=6 or len(rows)<16 or rows.dtype.kind not in 'iu':
            raise ValueError('Supply at least 16 rows of six integers')
        rows=rows[-16:]
        if (np.any(rows<1) or np.any(rows[:,:5]>69) or np.any(rows[:,5]>26)
                or any(len(set(r[:5]))!=5 for r in rows)):
            raise ValueError('Out-of-range ball or repeated white ball')
        weights=self.config['weights']['powerball'] if weights is None else weights
        models={kind:{} for kind in (*KINDS,'ensemble','dynamic')}
        for color,balls,k in [('white',rows[:,:5],5),('red',rows[:,5:],1)]:
            x=np.zeros((16,GROUPS[color]),np.float32)
            np.put_along_axis(x,balls.astype(int)-1,1,axis=1)
            p={name:probabilities(self.networks[color+'_'+name],x[None],k)[0] for name in KINDS}
            w=weights[color]
            if not 0<=w<=1:
                raise ValueError('Expected a blend weight in [0,1]')
            p['ensemble']=(p['lstm']+p['transformer'])/2
            p['dynamic']=w*p['lstm']+(1-w)*p['transformer']
            for name,v in p.items():
                models[name][color]=dict(probabilities=v.tolist(),
                    picks=sorted((np.argsort(-v,kind='stable')[:k]+1).tolist()))
        assign(models)
        return models

    def pick3(self, session, draws, weights=None):
        """Pass at least 16 ordered, three-character digit strings."""
        if session not in ('day','night') or len(draws)<16 or any(
                not isinstance(d,str) or len(d)!=3 or not d.isascii() or not d.isdigit()
                for d in draws[-16:]):
            raise ValueError("Use day or night and at least 16 strings such as '007'")
        x=np.eye(10,dtype=np.float32)[[[int(c) for c in d] for d in draws[-16:]]]
        x=mx.array(x.reshape(1,16,30))
        a,b,m=[np.asarray(mx.softmax(self.networks[session+'_'+kind](x).reshape(3,10),
                                    axis=-1)).astype(float) for kind in KINDS]
        w=np.asarray(self.config['weights'][session] if weights is None else weights)
        if w.shape!=(3,) or not np.all((w>=0)&(w<=1)):
            raise ValueError('Expected three blend weights in [0,1]')
        p=np.stack((a,b,(a+b)/2,w[:,None]*a+(1-w[:,None])*b,m))
        picks=unique_picks(dict(probs=p))
        return {name:dict(pick=pick,probabilities=v.tolist()) for name,pick,v in
                zip(('lstm','transformer','ensemble','dynamic','mlp'),picks,p)}
