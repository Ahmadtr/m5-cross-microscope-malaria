"""Score every row of the revised M5 table (Table 2) per seed with the CodaMal-compatible scorer, from saved
prediction files, and compare mean +- SD with the values printed in the manuscript.
Writes results/revision/m5_table2_scores.json."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import glob, json, statistics as st, sys
from pathlib import Path
sys.path.insert(0, _REPO)
from m5mal.eval.score import score_run

R = _os.path.join(_M5_ROOT, r"results"); S = R + r"\revision\selpreds"
G = {  # row: (protocol, glob, manuscript mean, manuscript SD)
    "1000x YOLOv5m (no LCM)": ("m5_1000x", S + r"\v5m_s?", 46.3, 4.6),
    "1000x YOLOv8s defaults": ("m5_1000x", R + r"\yolov8s_m5_default_640_s*", 36.7, 0.9),
    "1000x YOLOv8s + YOLOv5 aug": ("m5_1000x", R + r"\yolov8s_m5_v5aug_640_s*", 36.0, 4.0),
    "1000x RF-DETR (no LCM)": ("m5_1000x", R + r"\rf_small_1000x_v5aug_640_s*", 52.8, 1.7),
    "1000x CodaMal": ("m5_1000x", S + r"\codamal_s?", 45.6, 1.7),
    "1000x CodaMal batch 32": ("m5_1000x", S + r"\codamal_bs32_s0", 48.8, None),
    "1000x YOLOv5m + transfer": ("m5_1000x", S + r"\v5m_xfer_s?", 62.2, 1.6),
    "1000x RF-DETR + transfer": ("m5_1000x", R + r"\rf_small_1000x_v5augxfer_640_s*", 66.4, 1.3),
    "1000x YOLOv5m oracle": ("m5_1000x", S + r"\v5m_oracle_s*", 65.0, 2.2),
    "1000x RF-DETR oracle": ("m5_1000x", R + r"\rf_small_1000x_v5auglcm_640_s*", 62.8, 2.8),
    "400x YOLOv5m (no LCM)": ("m5_400x", S + r"\v5m_400_s*", 43.2, 3.4),
    "400x RF-DETR (no LCM)": ("m5_400x", R + r"\rf_small_400x_v5aug_640_s*", 49.1, 0.9),
    "400x CodaMal": ("m5_400x", S + r"\codamal_400_s*", 47.0, 3.2),
    "400x YOLOv5m + transfer": ("m5_400x", S + r"\v5m_xfer_400_s*", 49.1, 1.7),
    "400x RF-DETR + transfer": ("m5_400x", R + r"\rf_small_400x_v5augxfer_640_s*", 51.5, 1.7),
}
out = {}
for row, (proto, pat, m_ms, sd_ms) in G.items():
    runs = sorted(p for p in glob.glob(pat) if Path(p).is_dir())
    vals = [score_run(Path(r), proto)["LCM"]["mAP50"] for r in runs]
    mean = round(st.mean(vals), 1) if vals else None
    sd = round(st.stdev(vals), 1) if len(vals) > 1 else None
    ok = vals and abs(mean - m_ms) <= 0.1 and (sd_ms is None or abs(sd - sd_ms) <= 0.1)
    out[row] = {"protocol": proto, "n": len(vals), "mean": mean, "sd": sd, "values": vals,
                "runs": [Path(r).name for r in runs], "manuscript": [m_ms, sd_ms], "matches_manuscript": bool(ok)}
    print(f"{'OK  ' if ok else 'DIFF'} {row:28s} n={len(vals)} {mean} +- {sd}  (paper {m_ms} +- {sd_ms})  {vals}", flush=True)
Path(R + r"\revision\m5_table2_scores.json").write_text(json.dumps(out, indent=1))
