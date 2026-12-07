"""Write rev_bench.bat (CRLF): waits for rev_dump3 (cmd PID given as argv[1]) to end, then runs bench_eff.py for each detector
in its own environment. Output: results/revision/efficiency.jsonl, log logs/rev_bench.log."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import sys
from pathlib import Path
R = _M5_ROOT; RES = R + r"\results"; LOG = R + r"\logs\rev_bench.log"; B = _HERE + r"\bench_eff.py"
PID = sys.argv[1]
ENV = {"codamal": R + r"\envs\codamal\Scripts\python.exe", "ultralytics": _PY_YOLOV8,
       "rfdetr": _PY_RFDETR}
jobs = [("codamal", "yolov5", RES + r"\codamal_repro\base_fair_s1\weights\best.pt", "YOLOv5m"),
        ("codamal", "yolov5", RES + r"\codamal_repro\codamal_ep_s0_bs16\weights\epoch44.pt", "CodaMal"),
        ("ultralytics", "yolov8", RES + r"\yolov8s_m5_default_640_s0\train\weights\best.pt", "YOLOv8s"),
        ("rfdetr", "rfdetr", RES + r"\rf_small_1000x_v5aug_640_s42\train\checkpoint_best_total.pth", "RF-DETR Small")]
L = ["@echo off", "set PYTHONUTF8=1", "set PYTHONIOENCODING=utf-8", "set YOLOv5_AUTOINSTALL=False",
     f"set YOLOV5_CONFIG_DIR={R}\\models\\yolov5cfg", f"set M5_CODAMAL_DIR={_REPO}\\third_party\\codamal\\CodaMal",
     f'echo ===== BENCH queued %date% %time% >> "{LOG}"', ":wait",
     f'tasklist /FI "PID eq {PID}" | find "{PID}" >nul', 'if not errorlevel 1 ( ping -n 31 127.0.0.1 >nul & goto wait )',
     f'echo ===== BENCH start %date% %time% >> "{LOG}"', f'cd /d "{R}\\code"']
for env, kind, w, tag in jobs:
    L.append(f'echo ===== {tag} %time% >> "{LOG}" & "{ENV[env]}" -u "{B}" {kind} "{w}" "{tag}" >> "{LOG}" 2>&1')
L.append(f'echo ===== BENCH DONE %date% %time% >> "{LOG}"')
out = Path(__file__).with_name("rev_bench.bat")
out.write_bytes(("\r\n".join(L) + "\r\n").encode("ascii"))
print("written", out)
