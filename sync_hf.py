"""Publish verified snapshots only to the owner's public model repository."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

ROOT=Path(__file__).resolve().parent
REPO='curia007/lotto-mlx'
ENDPOINT='https://huggingface.co'
STATE=ROOT/'updates/hf-sync.json'
from omlx_chat import DEST, DYNAMIC, install, templates
LOCAL=('model.safetensors','config.json','example_inputs.json')
GENERATED=('forecast/weights.safetensors','forecast/params.json','example_inputs.json')+DYNAMIC
FILES=LOCAL+('README.md','requirements.txt','example.py','lotto_mlx.py','networks.py','picks.py')


def fingerprint():
    result={}
    for directory,prefixes in [('updates',['white_','red_']),('idaho/Day',['']),('idaho/Night',[''])]:
        folder=(ROOT/directory/'latest').resolve(strict=True)
        for prefix in prefixes:
            for kind in ('lstm','transformer','mlp'):
                name=prefix+kind+'.safetensors'
                result[directory+'/'+name]=[folder.name,hashlib.sha256((folder/name).read_bytes()).hexdigest()]
    return result


def public_info(api):
    info=api.model_info(REPO)
    if info.private is not False or info.id!=REPO:
        raise RuntimeError('Stopped: expected public repository '+REPO)
    return info


def save_state(state):
    tmp=STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state,indent=2))
    tmp.replace(STATE)


def sync():
    os.chdir(ROOT)
    with (ROOT/'updates/hf-sync.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sync_locked()


def sync_locked():
    previous=json.loads(STATE.read_text()) if STATE.exists() else {}
    if previous and not previous.get('verified'):
        verify(HfApi(endpoint=ENDPOINT,token=True),previous)
        previous['verified']=True
        save_state(previous)
    if previous.get('layout')!='qwen3':
        raise RuntimeError('Public chat migration not complete')
    with (ROOT/'updates/lock').open('a') as power,(ROOT/'idaho/lock').open('a') as pick:
        for handle in (power,pick):
            fcntl.flock(handle,fcntl.LOCK_SH)
        current=fingerprint()
        if current==previous.get('checkpoints'):
            print('No checkpoint changes',flush=True)
            return
        subprocess.run([sys.executable,'-B','export_hf.py'],check=True,timeout=180)
        folder=ROOT/'Models/lotto-mlx'
        if any((folder/f).is_symlink() or not (folder/f).is_file() for f in FILES):
            raise RuntimeError('Invalid export files')
        install()
        payload={remote:(folder/local).read_bytes() for remote,local in zip(GENERATED,LOCAL)}
        payload.update({k:v.encode() for k,v in templates().items()})
        through=json.loads(payload['forecast/params.json'])['through']
    api=HfApi(endpoint=ENDPOINT,token=True)
    if api.whoami()['name']!=REPO.split('/')[0]:
        raise RuntimeError('Unexpected Hugging Face account')
    info=public_info(api)
    if previous and previous['commit']!=info.sha:
        raise RuntimeError('Remote revision changed outside this updater. Review before syncing.')
    if not previous and any(s.rfilename!='.gitattributes' for s in info.siblings):
        raise RuntimeError('Initial upload requires empty repository')
    ops=[CommitOperationAdd(path_in_repo=name,path_or_fileobj=content) for name,content in payload.items()]
    message='MLX draw models · '+', '.join(f'{k} {v}' for k,v in through.items())
    commit=api.create_commit(REPO,operations=ops,commit_message=message,parent_commit=info.sha)
    state=dict(commit=commit.oid,through=through,checkpoints=current,
               layout='qwen3',chat_sha256=previous['chat_sha256'],
               uploaded=datetime.now(timezone.utc).isoformat())
    save_state(state)
    print('Uploaded',commit.commit_url,flush=True)
    verify(api,state)
    state["verified"]=True
    save_state(state)


def verify(api,state):
    info=public_info(api)
    if info.sha!=state['commit']:
        raise RuntimeError('Unexpected Hub revision')
    remote=api.model_info(REPO,revision=info.sha,files_metadata=True)
    weights=next(f for f in remote.siblings if f.rfilename=='model.safetensors')
    if weights.lfs.sha256!=state['chat_sha256']:
        raise RuntimeError('Chat weight mismatch')
    folder=ROOT/'Models/lotto-mlx'
    check={remote:folder/local for remote,local in zip(GENERATED,LOCAL)}
    check.update({key:DEST/key for key in DYNAMIC+('config.json','tokenizer.json','model.safetensors.index.json')})
    with tempfile.TemporaryDirectory() as cache:
        for name,path in check.items():
            downloaded=hf_hub_download(REPO,name,revision=info.sha,cache_dir=cache,
                                       token=True,endpoint=ENDPOINT)
            if Path(downloaded).read_bytes()!=path.read_bytes():
                raise RuntimeError('Remote file mismatch: '+name)
    print('Verified public chat revision',info.sha,flush=True)


if __name__=='__main__':
    sync()
