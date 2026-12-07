@echo off
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set YOLOv5_AUTOINSTALL=False
set YOLOV5_CONFIG_DIR=%M5_ROOT%\models\yolov5cfg
set M5_CODAMAL_DIR=%M5_REPO%\third_party\codamal\CodaMal
echo ===== BENCH queued %date% %time% >> "%M5_ROOT%\logs\rev_bench.log"
:wait
tasklist /FI "PID eq 20932" | find "20932" >nul
if not errorlevel 1 ( ping -n 31 127.0.0.1 >nul & goto wait )
echo ===== BENCH start %date% %time% >> "%M5_ROOT%\logs\rev_bench.log"
cd /d "%M5_REPO%\revision\scripts"
echo ===== YOLOv5m %time% >> "%M5_ROOT%\logs\rev_bench.log" & "%PY_CODAMAL%" -u "%M5_REPO%\revision\scripts\bench_eff.py" yolov5 "%M5_ROOT%\results\codamal_repro\base_fair_s1\weights\best.pt" "YOLOv5m" >> "%M5_ROOT%\logs\rev_bench.log" 2>&1
echo ===== CodaMal %time% >> "%M5_ROOT%\logs\rev_bench.log" & "%PY_CODAMAL%" -u "%M5_REPO%\revision\scripts\bench_eff.py" yolov5 "%M5_ROOT%\results\codamal_repro\codamal_ep_s0_bs16\weights\epoch44.pt" "CodaMal" >> "%M5_ROOT%\logs\rev_bench.log" 2>&1
echo ===== YOLOv8s %time% >> "%M5_ROOT%\logs\rev_bench.log" & "%PY_YOLOV8%" -u "%M5_REPO%\revision\scripts\bench_eff.py" yolov8 "%M5_ROOT%\results\yolov8s_m5_default_640_s0\train\weights\best.pt" "YOLOv8s" >> "%M5_ROOT%\logs\rev_bench.log" 2>&1
echo ===== RF-DETR Small %time% >> "%M5_ROOT%\logs\rev_bench.log" & "%PY_RFDETR%" -u "%M5_REPO%\revision\scripts\bench_eff.py" rfdetr "%M5_ROOT%\results\rf_small_1000x_v5aug_640_s42\train\checkpoint_best_total.pth" "RF-DETR Small" >> "%M5_ROOT%\logs\rev_bench.log" 2>&1
echo ===== BENCH DONE %date% %time% >> "%M5_ROOT%\logs\rev_bench.log"
