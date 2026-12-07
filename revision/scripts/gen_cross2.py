"""Write rev_cross2.bat (CRLF): cross-dataset inference for the revision's final model sets.
A) BBBC041 (new 80/10/10 split) models -> M5 LCM test, scales 1.39 (main), 1.18, 1.6 (+-15%), 1 (no matching).
B) M5 models -> BBBC041 same-acquisition held-out test (BBBC_r samtest), scale 0.65.
C) M5 models added in the revision -> BBBC041 official test, scales 0.65, 0.55, 0.75, 1.
Every run is skipped if its predictions.json exists, so the file can be re-launched after an interruption."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json
from pathlib import Path
R = _M5_ROOT; RES = R + r"\results"; OUT = RES + r"\revision\cross2"; LOG = R + r"\logs\rev_cross2.log"
PY = {"rf": _PY_RFDETR,
      "yolov5": R + r"\envs\codamal\Scripts\python.exe", "yolov8": _PY_YOLOV8}
sel = json.loads((Path(__file__).resolve().parents[1] / "results" / "epoch_selection.json").read_text())
coda = [(f"codamal_s{s}", RES + rf"\codamal_repro\codamal_ep_s{s}_bs16\weights\epoch{sel[f'codamal_ep_s{s}_bs16']['val_selected'][0]}.pt") for s in range(5)]
rfseeds = (42, 1, 2, 3, 4)
bbbc_models = [("rf", f"rf_s{s}", RES + rf"\rf_small_bbbc_r_v5aug_640_s{s}\train\checkpoint_best_total.pth") for s in rfseeds] + \
              [("yolov5", f"v5m_s{s}", RES + rf"\codamal_repro\bbbcr_v5m_s{s}\weights\best.pt") for s in range(5)] + \
              [("yolov8", f"v8s_s{s}", RES + rf"\yolov8s_bbbc_r_default_640_s{s}\train\weights\best.pt") for s in range(5)]
m5_all = [("rf", f"rf_nolcm_s{s}", RES + rf"\rf_small_1000x_v5aug_640_s{s}\train\checkpoint_best_total.pth") for s in rfseeds] + \
         [("rf", f"rf_paired_s{s}", RES + rf"\rf_small_1000x_v5augxfer_640_s{s}\train\checkpoint_best_total.pth") for s in rfseeds] + \
         [("yolov5", f"v5m_s{s}", RES + rf"\codamal_repro\base_fair_s{s}\weights\best.pt") for s in (1, 2, 3, 4)] + \
         [("yolov5", f"v5m_xfer_s{s}", RES + rf"\codamal_repro\xfer_s{s}\weights\best.pt") for s in range(5)] + \
         [("yolov5", t, w) for t, w in coda]
m5_new = [m for m in m5_all if m[1] in ("rf_paired_s3", "rf_paired_s4", "v5m_xfer_s3", "v5m_xfer_s4") or m[1].startswith("codamal")]
jobs = [(m, "m5", "LCM", s) for s in (1.39, 1.18, 1.6, 1) for m in bbbc_models] + \
       [(m, "bbbc_r", "SAMTEST", 0.65) for m in m5_all] + \
       [(m, "bbbc", "LCM", s) for s in (0.65, 0.55, 0.75, 1) for m in m5_new]
L = ["@echo off", "set PYTHONUTF8=1", "set PYTHONIOENCODING=utf-8", "set YOLOv5_AUTOINSTALL=False",
     f"set YOLOV5_CONFIG_DIR={R}\\models\\yolov5cfg", f"set M5_DATA_ROOT={R}\\data",
     f"set M5_CODAMAL_DIR={_REPO}\\third_party\\codamal\\CodaMal", f'cd /d "{_REPO}"',
     f'echo ===== CROSS2 start %date% %time% ({len(jobs)} runs) >> "{LOG}"']
for i, ((kind, tag, w), tgt, key, s) in enumerate(jobs, 1):
    o = f"{OUT}\\{tgt}\\{tag}_x{s:g}"
    mod = "m5mal.eval.cross_yolov5" if kind == "yolov5" else "m5mal.eval.cross_dataset"
    args = f'--weights "{w}"' if kind == "yolov5" else f'--model {kind} {"--pad-square " if kind == "rf" else ""}--weights "{w}"'
    L.append(f'if exist "{o}\\predictions.json" (echo skip {tgt} {tag} x{s:g} >> "{LOG}") else (echo ===== [{i}] {tgt} {tag} x{s:g} %time% >> "{LOG}" & '
             f'"{PY[kind]}" -u -m {mod} {args} --keys {key} --target {tgt} --scale {s:g} --out "{o}" >> "{LOG}" 2>&1)')
L.append(f'echo ===== CROSS2 DONE %date% %time% >> "{LOG}"')
out = Path(__file__).with_name("rev_cross2.bat")
out.write_bytes(("\r\n".join(L) + "\r\n").encode("ascii"))
print("written", out, len(jobs), "runs;", "codamal epochs:", [w.split("\\")[-1] for _, w in coda])
