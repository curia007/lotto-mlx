import csv
import json
import tempfile
import unittest
from pathlib import Path
from datetime import date
from research.ensemble import combine
from research.tracking import export, next_draw


class Tracking(unittest.TestCase):
    def test_settlement(self):
        self.assertEqual(next_draw(date(2026,12,30)), date(2027,1,2))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            folder = out/"2026-12-28"
            folder.mkdir()
            forecast = folder/"forecast.json"
            models = {name: {"white": dict(picks=[1,2,3,4,last], probabilities=[5/69]*69),
                             "red": dict(picks=[last], probabilities=[1/26]*26)}
                      for name,last in [("lstm",5),("transformer",6)]}
            models["lstm"]["red"]["probabilities"] = [0]*4+[0.6,0,0.4]+[0]*19
            models["transformer"]["red"]["probabilities"] = [0]*4+[0,0.6,0.4]+[0]*19
            models["ensemble"] = combine(models)
            self.assertEqual(models["ensemble"]["red"]["picks"], [7])
            forecast.write_text(json.dumps(dict(draw="2026-12-30", trained_through=folder.name,
                                               created="2026-12-29", models=models)))
            original = forecast.read_bytes()
            f = json.loads(original)
            games = [(out/"w",69,5,"white"),(out/"r",26,1,"red")]
            for path,n,k,c in games:
                path.write_text("Date,"+",".join(f"N{i+1}" for i in range(k))+"\n")
            export(out,games)
            self.assertEqual((out/"predictions.csv").read_text().count("pending"),3)
            for path,n,k,c in games:
                with path.open("a") as stream:
                    csv.writer(stream).writerow([f["draw"], *f["models"]["lstm"][c]["picks"]])
            for _ in range(2):
                export(out,games)
            with (out/"accuracy.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["scored_draws"] for r in rows],["1","1","1"])
            self.assertEqual([r["all_six_count"] for r in rows],["1","0","0"])
            self.assertEqual(original,forecast.read_bytes())
