"""Package current numerical forecasts as context for a real Qwen3 chat model."""
from pathlib import Path
import json
import os
import shutil
import tempfile

ROOT=Path(__file__).resolve().parent
PARENT=Path.home()/'.omlx/models/curia007'
BASE=PARENT/'lottery-chat'
DEST=PARENT/'lotto-mlx'
STATIC=('config.json','model.safetensors','model.safetensors.index.json','tokenizer.json')
DYNAMIC=('chat_template.jinja','tokenizer_config.json')


def context():
    games=json.loads((ROOT/'updates/overview.json').read_text())
    text=['You are Lotto MLX. Answer questions using only this saved draw snapshot. '
          'Copy picks exactly, including leading zeros. Never generate substitute numbers. '
          'Only report the game requested. Predictions are experimental and do not improve fair draw odds. '
          'Dates are draw dates. If data is missing say so. For older comparisons use the local Draw Tracker dashboard.']
    for name,g in games.items():
        text.append(f"\n{name}. Latest published result {g['day']}: {g['result']}.")
        if g['target']:
            text.append(f"{name} predictions for {g['target']}:")
            for model in g['models']:
                p=model['pick']
                if p:
                    pick=' '.join(p[:5])+' + Red '+p[5] if name=='Powerball' else ''.join(p)
                    text.append(model['name']+' = '+pick)
        else:
            text.append(f'{name}: No pending forecast. Do not give picks for this session.')
    return '\n'.join(text)


def templates():
    # Add the snapshot as system context without discarding the client's system message.
    prompt=context()
    prefix="""{%- set snapshot = """+json.dumps(prompt)+""" -%}
{%- if messages and messages[0].role == 'system' -%}
{%- set messages = [{'role':'system','content':messages[0].content ~ '\\n' ~ snapshot}] + messages[1:] -%}
{%- else -%}
{%- set messages = [{'role':'system','content':snapshot}] + messages -%}
{%- endif -%}
{%- set enable_thinking = false -%}
"""
    template=prefix+(BASE/'chat_template.jinja').read_text()
    config=json.loads((BASE/'tokenizer_config.json').read_text())
    config['chat_template']=template
    return {'chat_template.jinja':template,'tokenizer_config.json':json.dumps(config,indent=2)}


def install():
    if not DEST.exists():
        with tempfile.TemporaryDirectory(dir=PARENT) as tmp:
            folder=Path(tmp)/'package'
            folder.mkdir()
            for name in STATIC:
                shutil.copy2(BASE/name,folder/name)
            for name,text in templates().items():
                (folder/name).write_text(text)
            (folder/'README.md').write_text('# Lotto MLX\n\nLocal oMLX chat snapshot built from curia007/lottery-chat (Qwen3-4B, Apache-2.0).\n')
            folder.rename(DEST)
        return True
    if DEST.is_symlink() or 'Local oMLX chat snapshot' not in (DEST/'README.md').read_text():
        raise RuntimeError('Existing model folder is not managed by this installer')
    changed=False
    for name,text in templates().items():
        path=DEST/name
        if path.read_text()!=text:
            tmp=DEST/(name+'.tmp')
            tmp.write_text(text)
            os.replace(tmp,path)
            changed=True
    return changed


if __name__=='__main__':
    print('Updated' if install() else 'Already current', DEST)
