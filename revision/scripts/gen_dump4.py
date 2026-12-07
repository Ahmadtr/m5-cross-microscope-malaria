"""Write rev_dump4.bat (CRLF): HCM VALIDATION (1000x, 45 images) detections of
  - the same YOLOv5-based checkpoints as rev_dump2 (selpreds) -> results/revision/selpreds_hcmval/<tag>, via cross_yolov5;
  - the two RF-DETR transfer runs still missing them (s3, s4)   -> results/revision/hcmval/<run>, via predict_split;
then runs the efficiency benchmark (bench_eff.py) for each detector. Used to fix each model's operating threshold on
source-microscope validation data (R2.9, R3.M11a, R3.m9). Resumable: finished outputs are skipped."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json
from pathlib import Path
R = _M5_ROOT; RES = R + r"\results"; CR = RES + r"\codamal_repro"; LOG = R + r"\logs\rev_dump4.log"
PYC = R + r"\envs\codamal\Scripts\python.exe"; PYR = _PY_RFDETR
PYA = _PY_YOLOV8; B = _HERE + r"\bench_eff.py"
sel = json.loads((Path(__file__).resolve().parents[1] / "results" / "epoch_selection.json").read_text())
yolo = [(f"codamal_s{s}", CR + rf"\codamal_ep_s{s}_bs16\weights\epoch{sel[f'codamal_ep_s{s}_bs16']['val_selected'][0]}.pt") for s in range(5)] + \
       [("v5m_s0", CR + r"\base\weights\epoch59.pt")] + [(f"v5m_s{s}", CR + rf"\base_fair_s{s}\weights\best.pt") for s in (1, 2, 3, 4)] + \
       [(f"v5m_xfer_s{s}", CR + rf"\xfer_s{s}\weights\best.pt") for s in range(5)]
rf = ["rf_small_1000x_v5augxfer_640_s3", "rf_small_1000x_v5augxfer_640_s4"]
bench = [(PYC, "yolov5", CR + r"\base_fair_s1\weights\best.pt", "YOLOv5m"),
         (PYC, "yolov5", CR + r"\codamal_ep_s0_bs16\weights\epoch44.pt", "CodaMal"),
         (PYA, "yolov8", RES + r"\yolov8s_m5_default_640_s0\train\weights\best.pt", "YOLOv8s"),
         (PYR, "rfdetr", RES + r"\rf_small_1000x_v5aug_640_s42\train\checkpoint_best_total.pth", "RF-DETR Small")]
L = ["@echo off", "set PYTHONUTF8=1", "set PYTHONIOENCODING=utf-8", "set YOLOv5_AUTOINSTALL=False",
     f"set YOLOV5_CONFIG_DIR={R}\\models\\yolov5cfg", f"set M5_DATA_ROOT={R}\\data",
     f"set M5_CODAMAL_DIR={_REPO}\\third_party\\codamal\\CodaMal", f'cd /d "{_REPO}"',
     f'echo ===== DUMP4 start %date% %time% >> "{LOG}"']
for tag, w in yolo:
    o = f"{RES}\\revision\\selpreds_hcmval\\{tag}"
    L.append(f'if exist "{o}\\predictions.json" (echo skip {tag} >> "{LOG}") else (echo ===== {tag} %time% >> "{LOG}" & '
             f'"{PYC}" -u -m m5mal.eval.cross_yolov5 --weights "{w}" --keys HCMVAL --target m5val --scale 1 --out "{o}" >> "{LOG}" 2>&1)')
for run in rf:
    o = f"{RES}\\revision\\hcmval\\{run}"
    L.append(f'if exist "{o}\\predictions.json" (echo skip {run} >> "{LOG}") else (echo ===== {run} %time% >> "{LOG}" & '
             f'"{PYR}" -u -m m5mal.eval.predict_split --run "{RES}\\{run}" --imgsz 640 --dataset HCM_1000x --split val --key HCMVAL --out "{o}" >> "{LOG}" 2>&1)')
L.append(f'echo ===== BENCH start %date% %time% >> "{LOG}"')
for py, kind, w, tag in bench:
    L.append(f'echo ===== bench {tag} %time% >> "{LOG}" & "{py}" -u "{B}" {kind} "{w}" "{tag}" >> "{LOG}" 2>&1')
L.append(f'echo ===== DUMP4 DONE %date% %time% >> "{LOG}"')
out = Path(__file__).with_name("rev_dump4.bat")
out.write_bytes(("\r\n".join(L) + "\r\n").encode("ascii"))
print("written", out, len(yolo) + len(rf), "dumps +", len(bench), "benchmarks")
