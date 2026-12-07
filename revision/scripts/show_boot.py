"""Print every metric of the bootstrap result files (per method value + 95% interval, difference + interval)."""
import json, sys
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "results" / "bootstrap"
for f in sorted(D.glob(sys.argv[1] if len(sys.argv) > 1 else "*.json")):
    d = json.loads(f.read_text())
    print("==", f.stem, d["unit"], "missing:", d.get("resamples_missing_stage"))
    for metric, r in d["results"].items():
        parts = [f"{k}: {v['value']} [{v['ci95'][0]}, {v['ci95'][1]}]" for k, v in r.items()]
        print(f"   {metric:16s}", " | ".join(parts))
