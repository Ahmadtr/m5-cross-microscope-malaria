"""Write rev_dump2.bat (CRLF): after rev_cross2.bat (cmd PID 24560) finishes, save M5 1000x LCM-test detections of every
YOLOv5-based model at its test-independent checkpoint, all through the same pipeline (cross_yolov5 at scale 1 = plain
val.py preprocessing), for the slide-level bootstrap:
  CodaMal s0-4: epoch chosen on HCM validation (epoch_selection.json); YOLOv5m s0: epoch 59 of 'base' (best HCM-val fitness);
  YOLOv5m s1-4 (base_fair_s*) and YOLOv5m+transfer s0-4 (xfer_s*): best.pt, which YOLOv5 chose on HCM validation."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json
from pathlib import Path
R = _M5_ROOT; CR = R + r"\results\codamal_repro"; OUT = R + r"\results\revision\selpreds"; LOG = R + r"\logs\rev_dump2.log"
PY = R + r"\envs\codamal\Scripts\python.exe"
sel = json.loads((Path(__file__).resolve().parents[1] / "results" / "epoch_selection.json").read_text())
runs = [(f"codamal_s{s}", CR + rf"\codamal_ep_s{s}_bs16\weights\epoch{sel[f'codamal_ep_s{s}_bs16']['val_selected'][0]}.pt") for s in range(5)] + \
       [("v5m_s0", CR + r"\base\weights\epoch59.pt")] + [(f"v5m_s{s}", CR + rf"\base_fair_s{s}\weights\best.pt") for s in (1, 2, 3, 4)] + \
       [(f"v5m_xfer_s{s}", CR + rf"\xfer_s{s}\weights\best.pt") for s in range(5)]
L = ["@echo off", "set PYTHONUTF8=1", "set PYTHONIOENCODING=utf-8", "set YOLOv5_AUTOINSTALL=False",
     f"set YOLOV5_CONFIG_DIR={R}\\models\\yolov5cfg", f"set M5_DATA_ROOT={R}\\data",
     f"set M5_CODAMAL_DIR={_REPO}\\third_party\\codamal\\CodaMal", f'cd /d "{_REPO}"',
     f'echo ===== DUMP2 queued %date% %time%, waiting for rev_cross2 >> "{LOG}"', ":wait",
     'tasklist /FI "PID eq 24560" | find "24560" >nul', 'if not errorlevel 1 ( ping -n 61 127.0.0.1 >nul & goto wait )',
     f'echo ===== DUMP2 start %date% %time% >> "{LOG}"']
for tag, w in runs:
    o = f"{OUT}\\{tag}"
    L.append(f'if exist "{o}\\predictions.json" (echo skip {tag} >> "{LOG}") else (echo ===== {tag} %time% >> "{LOG}" & '
             f'"{PY}" -u -m m5mal.eval.cross_yolov5 --weights "{w}" --keys LCM --target m5 --scale 1 --out "{o}" >> "{LOG}" 2>&1)')
L.append(f'echo ===== DUMP2 DONE %date% %time% >> "{LOG}"')
out = Path(__file__).with_name("rev_dump2.bat")
out.write_bytes(("\r\n".join(L) + "\r\n").encode("ascii"))
print("written", out, len(runs), "runs")
