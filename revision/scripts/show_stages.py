"""Print per-stage AP of every group in final_scores.json (for the four-stage cross-dataset table, R2.6)."""
import json
from pathlib import Path
d = json.loads((Path(__file__).resolve().parents[1] / "results" / "final_scores.json").read_text())
for g, v in d.items():
    print(f"{g:26s} n={v['n']} {v['mean']:5.1f} +- {v['sd']}  R {v['ring']:5.1f}  T {v['trophozoite']:5.1f}  S {v['schizont']:5.1f}  G {v['gametocyte']:5.1f}")
