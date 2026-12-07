@echo off
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set YOLOv5_AUTOINSTALL=False
set YOLOV5_CONFIG_DIR=%M5_ROOT%\models\yolov5cfg
set M5_DATA_ROOT=%M5_REPO%_data
set M5_CODAMAL_DIR=%M5_REPO%\third_party\codamal\CodaMal
cd /d "%M5_REPO%"
echo ===== V5DUMP start %date% %time% >> "%M5_ROOT%\logs\rev_v5dump.log"
if not exist "%M5_ROOT%\results\codamal_repro\base\predictions.json" (echo ===== base %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\base" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\base_fair_s1\predictions.json" (echo ===== base_fair_s1 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\base_fair_s1" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\base_fair_s2\predictions.json" (echo ===== base_fair_s2 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\base_fair_s2" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\base_fair_s3\predictions.json" (echo ===== base_fair_s3 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\base_fair_s3" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\base_fair_s4\predictions.json" (echo ===== base_fair_s4 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\base_fair_s4" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\xfer_s0\predictions.json" (echo ===== xfer_s0 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\xfer_s0" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\xfer_s1\predictions.json" (echo ===== xfer_s1 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\xfer_s1" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\xfer_s2\predictions.json" (echo ===== xfer_s2 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\xfer_s2" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\codamal_s0_bs16\predictions.json" (echo ===== codamal_s0_bs16 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\codamal_s0_bs16" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\codamal_s1_bs16\predictions.json" (echo ===== codamal_s1_bs16 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\codamal_s1_bs16" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\codamal_s2_bs16\predictions.json" (echo ===== codamal_s2_bs16 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\codamal_s2_bs16" --protocol m5_1000x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\base400_fair_s0\predictions.json" (echo ===== base400_fair_s0 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\base400_fair_s0" --protocol m5_400x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\base400_fair_s1\predictions.json" (echo ===== base400_fair_s1 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\base400_fair_s1" --protocol m5_400x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
if not exist "%M5_ROOT%\results\codamal_repro\base400_fair_s2\predictions.json" (echo ===== base400_fair_s2 %time% >> "%M5_ROOT%\logs\rev_v5dump.log" & "%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\base400_fair_s2" --protocol m5_400x >> "%M5_ROOT%\logs\rev_v5dump.log" 2>&1)
echo ===== V5DUMP DONE %date% %time% >> "%M5_ROOT%\logs\rev_v5dump.log"
