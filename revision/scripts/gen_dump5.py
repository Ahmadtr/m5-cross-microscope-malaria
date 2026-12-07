"""Write rev_dump5.bat (CRLF): LCM-test detections of the YOLOv5-based runs of Table 2 that were scored from training
logs only, so that every run in the table has a saved prediction file (for the release) and is re-scored by our scorer.
All runs used the *_fair.yaml configurations (validation = HCM validation), so best.pt is the test-independent checkpoint.
Output: results/revision/selpreds/<tag>. Resumable."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
from pathlib import Path
R = _M5_ROOT; CR = R + r"\results\codamal_repro"; OUT = R + r"\results\revision\selpreds"; LOG = R + r"\logs\rev_dump5.log"
PY = R + r"\envs\codamal\Scripts\python.exe"
runs = [(f"v5m_oracle_s{s}", f"oracle_s{s}", "m5") for s in range(5)] + \
       [("codamal_bs32_s0", "codamal_s0_bs32_retry", "m5")] + \
       [(f"v5m_400_s{s}", f"base400_fair_s{s}", "m5_400") for s in range(5)] + \
       [(f"v5m_xfer_400_s{s}", f"xfer400_s{s}", "m5_400") for s in range(5)] + \
       [(f"codamal_400_s{s}", f"codamal400_s{s}_bs16", "m5_400") for s in range(5)]
L = ["@echo off", "set PYTHONUTF8=1", "set PYTHONIOENCODING=utf-8", "set YOLOv5_AUTOINSTALL=False",
     f"set YOLOV5_CONFIG_DIR={R}\\models\\yolov5cfg", f"set M5_DATA_ROOT={R}\\data",
     f"set M5_CODAMAL_DIR={_REPO}\\third_party\\codamal\\CodaMal", f'cd /d "{_REPO}"',
     f'echo ===== DUMP5 start %date% %time% >> "{LOG}"']
for tag, run, target in runs:
    o, w = f"{OUT}\\{tag}", f"{CR}\\{run}\\weights\\best.pt"
    L.append(f'if exist "{o}\\predictions.json" (echo skip {tag} >> "{LOG}") else (echo ===== {tag} %time% >> "{LOG}" & '
             f'"{PY}" -u -m m5mal.eval.cross_yolov5 --weights "{w}" --keys LCM --target {target} --scale 1 --out "{o}" >> "{LOG}" 2>&1)')
L.append(f'echo ===== DUMP5 DONE %date% %time% >> "{LOG}"')
out = Path(__file__).with_name("rev_dump5.bat")
out.write_bytes(("\r\n".join(L) + "\r\n").encode("ascii"))
print("written", out, len(runs), "runs")
