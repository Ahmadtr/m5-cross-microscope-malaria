"""Score every model group used in the revised Tables 2-4 with the CodaMal-compatible scorer (CPU only).
Writes results/revision/final_scores.json: {group: {n, mean, sd, values, ring, trophozoite, schizont, gametocyte, runs}}."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import glob, json, sys, statistics as st
from pathlib import Path
sys.path.insert(0, _REPO)
from m5mal.eval.score import score_run
R = _os.path.join(_M5_ROOT, r"results"); X, X2 = R + r"\revision\cross", R + r"\revision\cross2"
G = {  # group: (protocol, key, [globs])
 # BBBC041 trained on the new 80/10/10 split
 "bbbc_rf_samtest": ("bbbc_r", "SAMTEST", [R + r"\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s*"]),
 "bbbc_rf_test": ("bbbc_r", "LCM", [R + r"\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s*"]),
 "bbbc_v5m_samtest": ("bbbc_r", "SAMTEST", [R + r"\codamal_repro\bbbcr_v5m_s*"]),
 "bbbc_v5m_test": ("bbbc_r", "LCM", [R + r"\codamal_repro\bbbcr_v5m_s*"]),
 "bbbc_v8s_samtest": ("bbbc_r", "SAMTEST", [R + r"\yolov8s_bbbc_r_default_640_s*"]),
 "bbbc_v8s_test": ("bbbc_r", "LCM", [R + r"\yolov8s_bbbc_r_default_640_s*"]),
 # M5 -> BBBC041 (size factor 0.65 unless stated)
 "x_rf_nolcm_samtest": ("bbbc_r", "SAMTEST", [X2 + r"\bbbc_r\rf_nolcm_s*_x0.65"]),
 "x_rf_paired_samtest": ("bbbc_r", "SAMTEST", [X2 + r"\bbbc_r\rf_paired_s*_x0.65"]),
 "x_v5m_samtest": ("bbbc_r", "SAMTEST", [X2 + r"\bbbc_r\v5m_s?_x0.65"]),
 "x_v5m_xfer_samtest": ("bbbc_r", "SAMTEST", [X2 + r"\bbbc_r\v5m_xfer_s*_x0.65"]),
 "x_codamal_samtest": ("bbbc_r", "SAMTEST", [X2 + r"\bbbc_r\codamal_s*_x0.65"]),
 "x_rf_nolcm_test": ("bbbc", "LCM", [X + r"\bbbc\rf_nolcm_s*_x0.65"]),
 "x_rf_paired_test": ("bbbc", "LCM", [X + r"\bbbc\rf_paired_s*_x0.65", X2 + r"\bbbc\rf_paired_s*_x0.65"]),
 "x_v5m_test": ("bbbc", "LCM", [X + r"\bbbc\v5m_s?_x0.65"]),
 "x_v5m_xfer_test": ("bbbc", "LCM", [X + r"\bbbc\v5m_xfer_s*_x0.65", X2 + r"\bbbc\v5m_xfer_s*_x0.65"]),
 "x_codamal_test": ("bbbc", "LCM", [X2 + r"\bbbc\codamal_s*_x0.65"]),
}
for f in ("0.55", "0.75", "1"):
    G[f"x_rf_nolcm_test_x{f}"] = ("bbbc", "LCM", [X + rf"\bbbc\rf_nolcm_s*_x{f}"])
    G[f"x_v5m_test_x{f}"] = ("bbbc", "LCM", [X + rf"\bbbc\v5m_s?_x{f}"])
for f in ("1.39", "1.18", "1.6", "1"):  # BBBC041 (new split) -> M5 LCM test
    for m in ("rf", "v5m", "v8s"):
        G[f"y_{m}_x{f}"] = ("m5_1000x", "LCM", [X2 + rf"\m5\{m}_s*_x{f}"])
out = {}
for g, (proto, key, pats) in G.items():
    runs = sorted({p for pat in pats for p in glob.glob(pat) if Path(p).is_dir()})
    vals, pcs = [], []
    for r in runs:
        res = score_run(Path(r), proto)
        if key not in res:
            continue
        vals.append(res[key]["mAP50"]); pcs.append(res[key]["per_class"])
    if not vals:
        print("!! no runs for", g); continue
    stage = {c: round(st.mean(p.get(c, 0.0) for p in pcs), 1) for c in ("ring", "trophozoite", "schizont", "gametocyte")}
    stage_sd = {c + "_sd": round(st.stdev([p.get(c, 0.0) for p in pcs]), 1) if len(pcs) > 1 else None for c in ("ring", "trophozoite")}
    out[g] = {"n": len(vals), "mean": round(st.mean(vals), 1), "sd": round(st.stdev(vals), 1) if len(vals) > 1 else None,
              "values": vals, **stage, **stage_sd, "runs": [Path(r).name for r in runs]}
    print(f"{g:28s} n={len(vals)} {out[g]['mean']:5.1f} +- {out[g]['sd']}  ring {stage['ring']}  troph {stage['trophozoite']}  {vals}")
Path(R + r"\revision\final_scores.json").write_text(json.dumps(out, indent=1))
