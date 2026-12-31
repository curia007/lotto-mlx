import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
URL = "https://data.ny.gov/resource/d6yy-54nr.csv?$limit=5000"
GAMES = [("history.csv",69,5,"white"),("powerball_red.csv",26,1,"red")]


def due():
    now = datetime.now(ZoneInfo("America/New_York")) - timedelta(hours=23)
    while now.weekday() not in (0,2,5):
        now -= timedelta(days=1)
    return str(now.date())


def update():
    os.chdir(ROOT)
    out = Path("updates")
    out.mkdir(exist_ok=True)
    lock = (out/"lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from research.tracking import refresh
    from research.dashboard import render
    from research.model_folders import publish_powerball
    publish_powerball()
    target = due()
    latest = out/"latest"
    if latest.exists() and latest.resolve().name >= target:
        refresh(out, GAMES)
        if not Path("Powerball.html").exists() or (out/"predictions.csv").stat().st_mtime_ns > Path("Powerball.html").stat().st_mtime_ns:
            render()
        return
    print(datetime.now(), "Checking through", target, flush=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        (work/"sources").mkdir()
        raw = work/"sources/ny.csv"
        subprocess.run(["/usr/bin/curl","-fsS","--retry","2","--max-time","60",
                        URL,"-o",raw],check=True)
        subprocess.run([sys.executable,ROOT/"prepare_history.py"],cwd=work,check=True)
        from research.data import load
        datasets = {}
        for name,n,k,label in GAMES:
            dates,y = load(work/name,n,k)
            old,prior = load(name,n,k)
            if dates[:len(old)] != old or not (prior == y[:len(old)]).all():
                raise ValueError("Archive regressed or changed existing draws: "+name)
            datasets[label] = y
        end = str(dates[-1])
        if end > target:
            raise ValueError("Unexpected future draw")
        if latest.exists() and latest.resolve().name == end:
            print("Waiting for publication")
            return
        dest = out/end
        if not dest.exists():
            from research.models import predict
            import numpy as np
            stage = work/"models"
            stage.mkdir()
            for name,n,k,label in GAMES:
                y = datasets[label]
                for kind in ("lstm","transformer","mlp"):
                    path = stage/f"{label}_{kind}.safetensors"
                    p = predict(kind,y,y[None,-16:],k,5,42,checkpoint=path)
                    if not np.isfinite(p).all() or not np.isclose(p.sum(),k):
                        raise ValueError("Invalid model output")
            (stage/"training.json").write_text(json.dumps(dict(last_draw=end,rows=len(dates),
                window=16,epochs=5,seed=42,source=URL),indent=2))
            stage.rename(dest)
        for name in ["sources/ny.csv","history.csv","powerball_red.csv"]:
            os.replace(work/name,name)
        (work/"latest").symlink_to(end)
        os.replace(work/"latest",latest)
        refresh(out, GAMES)
        if not Path("Powerball.html").exists() or (out/"predictions.csv").stat().st_mtime_ns > Path("Powerball.html").stat().st_mtime_ns:
            render()
        print(datetime.now(),"Published models through",end,flush=True)


if __name__ == "__main__":
    update()
