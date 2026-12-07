"""Score the YOLOv8s M5 1000x runs (Ultralytics defaults vs YOLOv5 augmentation) with the CodaMal-compatible scorer.
Writes results/revision/v8s_m5_scores.json."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import glob, json, sys, statistics as st
from pathlib import Path
sys.path.insert(0, _REPO)
from m5mal.eval.score import score_run
R = _os.path.join(_M5_ROOT, r"results")
out = {}
for cfg in ("default", "v5aug"):
    runs = sorted(p for p in glob.glob(R + rf"\yolov8s_m5_{cfg}_640_s*") if Path(p).is_dir())
    for key in ("LCM", "HCM"):
        vals, pcs = [], []
        for r in runs:
            res = score_run(Path(r), "m5_1000x")
            vals.append(res[key]["mAP50"]); pcs.append(res[key]["per_class"])
        g = f"v8s_{cfg}_{key}"
        out[g] = {"n": len(vals), "mean": round(st.mean(vals), 2), "sd": round(st.stdev(vals), 2), "values": vals,
                  **{c: round(st.mean(p.get(c, 0.0) for p in pcs), 1) for c in ("ring", "trophozoite", "schizont", "gametocyte")},
                  "runs": [Path(r).name for r in runs]}
        print(f"{g:20s} n={len(vals)} {out[g]['mean']:6.2f} +- {out[g]['sd']:.2f}  {vals}")
Path(R + r"\revision\v8s_m5_scores.json").write_text(json.dumps(out, indent=1))
