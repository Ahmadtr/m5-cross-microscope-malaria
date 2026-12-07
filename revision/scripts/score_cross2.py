"""Score the revision's cross-dataset runs (results/revision/cross2) and the selection dumps (results/revision/selpreds)
with the CodaMal-compatible scorer. Writes results/revision/cross2_scores.json with per-run scores and per-group
means (group = run name without seed and scale)."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json, re, sys, statistics as st
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, _REPO)
from m5mal.eval.score import score_run
R = Path(_os.path.join(_M5_ROOT, r"results\revision"))
out, groups = {}, defaultdict(list)
for folder, proto in (("cross2/m5", "m5_1000x"), ("cross2/bbbc_r", "bbbc_r"), ("cross2/bbbc", "bbbc"), ("selpreds", "m5_1000x")):
    for d in sorted((R / folder).iterdir()):
        if not (d / "predictions.json").exists():
            continue
        res = score_run(d, proto)
        for key, r in res.items():
            pc = r["per_class"]; rt = round((pc.get("ring", 0) + pc.get("trophozoite", 0)) / 2, 1)
            out[f"{folder}/{d.name}/{key}"] = {"mAP50": r["mAP50"], "per_class": pc, "ring_troph": rt}
            m = re.match(r"(.+?)_s\d+(_x[\d.]+)?$", d.name)
            groups[f"{folder}/{m.group(1)}{m.group(2) or ''}/{key}"].append(r["mAP50"])
summary = {g: {"n": len(v), "mean": round(st.mean(v), 1), "sd": round(st.stdev(v), 1) if len(v) > 1 else None, "values": v}
           for g, v in sorted(groups.items())}
for g, s in summary.items():
    print(f"{g:45s} n={s['n']}  {s['mean']:5.1f} +- {s['sd']}   {s['values']}")
(R / "cross2_scores.json").write_text(json.dumps({"runs": out, "groups": summary}, indent=1))
