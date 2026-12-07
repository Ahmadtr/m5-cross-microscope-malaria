@echo off
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set YOLOv5_AUTOINSTALL=False
set YOLOV5_CONFIG_DIR=%M5_ROOT%\models\yolov5cfg
set M5_DATA_ROOT=%M5_ROOT%\data
set M5_CODAMAL_DIR=%M5_REPO%\third_party\codamal\CodaMal
cd /d "%M5_REPO%"
if exist "%M5_ROOT%\results\revision\cross2\m5\v8s_s0_x1.39\predictions.json" (echo skip m5 v8s_s0 x1.39 >> "%M5_ROOT%\logs\rev_cross2.log") else (echo ===== [11] m5 v8s_s0 x1.39 %time% >> "%M5_ROOT%\logs\rev_cross2.log" & "%PY_YOLOV8%" -u -m m5mal.eval.cross_dataset --model yolov8 --weights "%M5_ROOT%\results\yolov8s_bbbc_r_default_640_s0\train\weights\best.pt" --keys LCM --target m5 --scale 1.39 --out "%M5_ROOT%\results\revision\cross2\m5\v8s_s0_x1.39" >> "%M5_ROOT%\logs\rev_cross2.log" 2>&1)
if exist "%M5_ROOT%\results\revision\cross2\bbbc_r\rf_nolcm_s42_x0.65\predictions.json" (echo skip bbbc_r rf_nolcm_s42 x0.65 >> "%M5_ROOT%\logs\rev_cross2.log") else (echo ===== [61] bbbc_r rf_nolcm_s42 x0.65 %time% >> "%M5_ROOT%\logs\rev_cross2.log" & "%PY_RFDETR%" -u -m m5mal.eval.cross_dataset --model rf --pad-square --weights "%M5_ROOT%\results\rf_small_1000x_v5aug_640_s42\train\checkpoint_best_total.pth" --keys SAMTEST --target bbbc_r --scale 0.65 --out "%M5_ROOT%\results\revision\cross2\bbbc_r\rf_nolcm_s42_x0.65" >> "%M5_ROOT%\logs\rev_cross2.log" 2>&1)
if exist "%M5_ROOT%\results\revision\cross2\bbbc_r\codamal_s0_x0.65\predictions.json" (echo skip bbbc_r codamal_s0 x0.65 >> "%M5_ROOT%\logs\rev_cross2.log") else (echo ===== [80] bbbc_r codamal_s0 x0.65 %time% >> "%M5_ROOT%\logs\rev_cross2.log" & "%PY_CODAMAL%" -u -m m5mal.eval.cross_yolov5 --weights "%M5_ROOT%\results\codamal_repro\codamal_ep_s0_bs16\weights\epoch44.pt" --keys SAMTEST --target bbbc_r --scale 0.65 --out "%M5_ROOT%\results\revision\cross2\bbbc_r\codamal_s0_x0.65" >> "%M5_ROOT%\logs\rev_cross2.log" 2>&1)
