"""Expose only trained weights, retaining dated checkpoint archives."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
KINDS = ('lstm', 'transformer', 'mlp')


def link(target, dest):
    if dest.is_symlink() and os.readlink(dest) == target:
        return
    if dest.exists() and not dest.is_symlink():
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as stage:
        tmp = Path(stage)/'link'
        tmp.symlink_to(target)
        tmp.replace(dest)


def expose(label, source, names):
    folder = ROOT/'Models'/label
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        link(os.path.relpath(source/name, folder), folder/name)


def publish_idaho(session, checkpoint):
    names = [f'{kind}.safetensors' for kind in KINDS]
    for name in names:
        if not (checkpoint/name).is_file() or not (checkpoint/name).stat().st_size:
            raise ValueError(f'Incomplete checkpoint: {checkpoint/name}')
    latest = checkpoint.parent/'latest'
    link(checkpoint.name, latest)
    expose('Idaho Pick 3 '+session, latest, names)


def publish_powerball():
    expose('Powerball', ROOT/'updates/latest',
           [f'{color}_{kind}.safetensors' for color in ('white','red') for kind in KINDS])
