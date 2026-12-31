"""One-time, revision-guarded migration of the public repository."""
import os
os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
import json,fcntl,hashlib
from huggingface_hub import HfApi,CommitOperationAdd
from sync_hf import REPO,ROOT,ENDPOINT,STATE,save_state
from omlx_chat import DEST,STATIC,DYNAMIC

def release():
    state=json.loads(STATE.read_text())
    api=HfApi(token=True,endpoint=ENDPOINT)
    assert api.whoami()['name']=='curia007'
    info=api.model_info(REPO)
    if info.private is not False or info.sha!=state['commit'] or info.sha!='dd878420db2bbcee9055564a4dbbe8779e245a72':
        raise RuntimeError('Visibility or expected revision changed')
    folder=ROOT/'Models/lotto-mlx'
    src={name:DEST/name for name in STATIC+DYNAMIC}
    src.update({'forecast/weights.safetensors':folder/'model.safetensors',
                'forecast/params.json':folder/'config.json','lotto_mlx.py':folder/'lotto_mlx.py',
                'FORECAST.md':folder/'README.md','README.md':ROOT/'chat_release/README.md',
                'LICENSE':ROOT/'chat_release/LICENSE'})
    base=api.model_info('curia007/lottery-chat',files_metadata=True)
    digest=next(f.lfs.sha256 for f in base.siblings if f.rfilename=='model.safetensors')
    with src['model.safetensors'].open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==digest
    print('Verified Qwen3 source weights',digest,flush=True)
    ops=[CommitOperationAdd(path_in_repo=n,path_or_fileobj=p) for n,p in src.items()]
    result=api.create_commit(REPO,operations=ops,parent_commit=info.sha,
        commit_message='Enable native oMLX chat with Qwen3 and keep numerical predictors under forecast/')
    state.update(commit=result.oid,verified=False,layout='qwen3',chat_sha256=digest)
    save_state(state)
    print(result.commit_url)

if __name__=='__main__':
    with (ROOT/'updates/hf-sync.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        release()
