"""Write rev_train2q.bat (CRLF): wait for TRAIN1 (PID 8112) -> RF-DETR proxy predictions on LCM train images with
transferred labels -> rev_proxy_score.py -> call the original rev_train2.bat (whose own wait then passes at once)."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
from pathlib import Path
R = _M5_ROOT
PY = _PY_RFDETR
LOG = R + r"\logs\rev_proxy.log"
runs = [("rf_small_1000x_512_s42", 512), ("rf_small_1000x_640_s42", 640), ("rf_small_1000x_640_s1", 640), ("rf_small_1000x_640_s2", 640),
        ("rf_small_1000x_1280_s42", 1280), ("rf_small_1000x_1280_s1", 1280), ("rf_small_1000x_1280_s2", 1280)] + \
       [(f"rf_small_1000x_v5aug_640_s{s}", 640) for s in (42, 1, 2, 3, 4)] + \
       [("rf_small_1000x_st05_1280_s42", 1280)] + [(f"rf_small_1000x_lcmaug2_1280_s{s}", 1280) for s in (42, 1, 2)]
L = ["@echo off", "setlocal", "set PYTHONUTF8=1", "set PYTHONIOENCODING=utf-8", f"set M5_DATA_ROOT={R}\\data", f'cd /d "{_REPO}"',
     f'echo ===== PROXY chain queued %date% %time%, waiting for TRAIN1 >> "{LOG}"', ":wait",
     'tasklist /FI "PID eq 8112" | find "8112" >nul', 'if not errorlevel 1 ( ping -n 121 127.0.0.1 >nul & goto wait )',
     f'echo ===== PROXY start %date% %time% >> "{LOG}"']
for r, s in runs:
    ck = f"{R}\\results\\{r}\\train\\checkpoint_best_total.pth"; o = f"{R}\\results\\revision\\proxy\\{r}"
    L.append(f'if exist "{ck}" (if not exist "{o}\\predictions.json" ("{PY}" -u -m m5mal.eval.predict_split --run "{R}\\results\\{r}" '
             f'--imgsz {s} --dataset LCM_1000x_xfer --split train --key PROXY --out "{o}" >> "{LOG}" 2>&1)) else (echo MISSING CKPT {r} >> "{LOG}")')
L.append(f'"{PY}" -u "{_HERE}\\rev_proxy_score.py" >> "{LOG}" 2>&1')
L.append(f'echo ===== PROXY done %date% %time%, handing over to TRAIN2 >> "{LOG}"')
L.append("endlocal")
L.append(f'call "{R}\\logs\\rev_train2.bat"')
out = Path(__file__).with_name("rev_train2q.bat")
out.write_bytes(("\r\n".join(L) + "\r\n").encode("ascii"))
print("written", out, len(L), "lines")
