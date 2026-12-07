@echo off
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set YOLOv5_AUTOINSTALL=False
set YOLOV5_CONFIG_DIR=%M5_ROOT%\models\yolov5cfg
set M5_CODAMAL_DIR=%M5_ROOT%\codamal\CodaMal
set M5_RESULTS_ROOT=%M5_ROOT%\results
echo ===== TRAIN2 queued %date% %time%, waiting for TRAIN1 >> "%M5_ROOT%\logs\rev_train2.log"
:wait
tasklist /FI "PID eq 8112" | find "8112" >nul
if not errorlevel 1 ( ping -n 121 127.0.0.1 >nul & goto wait )
echo ===== start %date% %time% >> "%M5_ROOT%\logs\rev_train2.log"
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\data\coco\HCM_1000x_v5auglcm\train\_annotations.coco.json" (echo ===== gen HCM_1000x_v5auglcm %time% >> "%M5_ROOT%\logs\rev_train2.log" & set M5SRC=HCM_1000x& "%PY_CODAMAL%" -u m5_v5aug_gen.py 4 HCM_1000x_v5auglcm HCM/train/1000x LCM/train/1000x >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_1000x_v5auglcm_640_s42\preds_test.json" (echo ===== rf_small_1000x_v5auglcm_640_s42 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 1000x 640 5 42 _v5auglcm >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_1000x_v5auglcm_640_s1\preds_test.json" (echo ===== rf_small_1000x_v5auglcm_640_s1 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 1000x 640 5 1 _v5auglcm >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_1000x_v5auglcm_640_s2\preds_test.json" (echo ===== rf_small_1000x_v5auglcm_640_s2 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 1000x 640 5 2 _v5auglcm >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_1000x_v5auglcm_640_s3\preds_test.json" (echo ===== rf_small_1000x_v5auglcm_640_s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 1000x 640 5 3 _v5auglcm >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_1000x_v5auglcm_640_s4\preds_test.json" (echo ===== rf_small_1000x_v5auglcm_640_s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 1000x 640 5 4 _v5auglcm >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\oracle_s0\weights\last.pt" (echo ===== oracle_s0 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_oracle_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 0 --name oracle_s0 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\oracle_s0"  >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\oracle_s1\weights\last.pt" (echo ===== oracle_s1 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_oracle_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 1 --name oracle_s1 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\oracle_s1"  >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\oracle_s2\weights\last.pt" (echo ===== oracle_s2 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_oracle_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 2 --name oracle_s2 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\oracle_s2"  >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\oracle_s3\weights\last.pt" (echo ===== oracle_s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_oracle_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 3 --name oracle_s3 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\oracle_s3"  >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\oracle_s4\weights\last.pt" (echo ===== oracle_s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_oracle_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 4 --name oracle_s4 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\oracle_s4"  >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\data\coco\HCM_400x_v5augxfer\train\_annotations.coco.json" (echo ===== gen HCM_400x_v5augxfer %time% >> "%M5_ROOT%\logs\rev_train2.log" & set M5SRC=HCM_400x& "%PY_CODAMAL%" -u m5_v5aug_gen.py 6 HCM_400x_v5augxfer HCM/train/400x LCMxfer/train/400x >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_400x_v5augxfer_640_s42\preds_test.json" (echo ===== rf_small_400x_v5augxfer_640_s42 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 400x 640 5 42 _v5augxfer >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_400x_v5augxfer_640_s1\preds_test.json" (echo ===== rf_small_400x_v5augxfer_640_s1 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 400x 640 5 1 _v5augxfer >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_400x_v5augxfer_640_s2\preds_test.json" (echo ===== rf_small_400x_v5augxfer_640_s2 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 400x 640 5 2 _v5augxfer >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_400x_v5augxfer_640_s3\preds_test.json" (echo ===== rf_small_400x_v5augxfer_640_s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 400x 640 5 3 _v5augxfer >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_400x_v5augxfer_640_s4\preds_test.json" (echo ===== rf_small_400x_v5augxfer_640_s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 400x 640 5 4 _v5augxfer >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_400x_v5aug_640_s3\preds_test.json" (echo ===== rf_small_400x_v5aug_640_s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 400x 640 5 3 _v5aug >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_400x_v5aug_640_s4\preds_test.json" (echo ===== rf_small_400x_v5aug_640_s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small 400x 640 5 4 _v5aug >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\xfer400_s0\weights\last.pt" (echo ===== xfer400_s0 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_400x_xfer_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 0 --name xfer400_s0 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\xfer400_s0" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\xfer400_s1\weights\last.pt" (echo ===== xfer400_s1 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_400x_xfer_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 1 --name xfer400_s1 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\xfer400_s1" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\xfer400_s2\weights\last.pt" (echo ===== xfer400_s2 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_400x_xfer_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 2 --name xfer400_s2 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\xfer400_s2" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\xfer400_s3\weights\last.pt" (echo ===== xfer400_s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_400x_xfer_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 3 --name xfer400_s3 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\xfer400_s3" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\xfer400_s4\weights\last.pt" (echo ===== xfer400_s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_400x_xfer_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 4 --name xfer400_s4 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\xfer400_s4" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\base400_fair_s3\weights\last.pt" (echo ===== base400_fair_s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_400x_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 3 --name base400_fair_s3 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\base400_fair_s3" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\base400_fair_s4\weights\last.pt" (echo ===== base400_fair_s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/m5_400x_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 4 --name base400_fair_s4 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\base400_fair_s4" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\codamal400_s0_bs16\weights\last.pt" (echo ===== codamal400_s0_bs16 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train_contrastive.py --data data/m5_400x_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 16 --seed 0 --name codamal400_s0_bs16 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\codamal400_s0_bs16" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\codamal400_s1_bs16\weights\last.pt" (echo ===== codamal400_s1_bs16 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train_contrastive.py --data data/m5_400x_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 16 --seed 1 --name codamal400_s1_bs16 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\codamal400_s1_bs16" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\codamal400_s2_bs16\weights\last.pt" (echo ===== codamal400_s2_bs16 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train_contrastive.py --data data/m5_400x_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 16 --seed 2 --name codamal400_s2_bs16 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\codamal400_s2_bs16" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\codamal400_s3_bs16\weights\last.pt" (echo ===== codamal400_s3_bs16 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train_contrastive.py --data data/m5_400x_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 16 --seed 3 --name codamal400_s3_bs16 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\codamal400_s3_bs16" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\codamal400_s4_bs16\weights\last.pt" (echo ===== codamal400_s4_bs16 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train_contrastive.py --data data/m5_400x_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 16 --seed 4 --name codamal400_s4_bs16 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\codamal400_s4_bs16" m5_400x_test.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_m5_default_640_s0\predictions.json" (echo ===== v8s m5 default s0 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py m5 default 0 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_m5_default_640_s1\predictions.json" (echo ===== v8s m5 default s1 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py m5 default 1 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_m5_default_640_s2\predictions.json" (echo ===== v8s m5 default s2 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py m5 default 2 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_m5_default_640_s3\predictions.json" (echo ===== v8s m5 default s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py m5 default 3 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_m5_default_640_s4\predictions.json" (echo ===== v8s m5 default s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py m5 default 4 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_m5_v5aug_640_s0\predictions.json" (echo ===== v8s m5 v5aug s0 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py m5 v5aug 0 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_m5_v5aug_640_s1\predictions.json" (echo ===== v8s m5 v5aug s1 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py m5 v5aug 1 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_m5_v5aug_640_s2\predictions.json" (echo ===== v8s m5 v5aug s2 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py m5 v5aug 2 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_m5_v5aug_640_s3\predictions.json" (echo ===== v8s m5 v5aug s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py m5 v5aug 3 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_m5_v5aug_640_s4\predictions.json" (echo ===== v8s m5 v5aug s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py m5 v5aug 4 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\data\coco\BBBC_r_v5aug\train\_annotations.coco.json" (echo ===== gen BBBC_r_v5aug %time% >> "%M5_ROOT%\logs\rev_train2.log" & set M5SRC=BBBC_r& "%PY_CODAMAL%" -u m5_v5aug_gen.py 8 BBBC_r_v5aug BBBC_r/train/all >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_bbbc_r_v5aug_640_s42\preds_test.json" (echo ===== rf_small_bbbc_r_v5aug_640_s42 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small bbbc 640 5 42 _r_v5aug >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%"
set M5_DATA_ROOT=%M5_ROOT%\data& if not exist "%M5_ROOT%\results\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s42\predictions.json" ("%PY_RFDETR%" -u -m m5mal.eval.predict_split --run "%M5_ROOT%\results\rf_small_bbbc_r_v5aug_640_s42" --imgsz 640 --spec BBBC_r:val:VAL BBBC_r:samtest:SAMTEST BBBC:test:LCM --out "%M5_ROOT%\results\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s42" >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_bbbc_r_v5aug_640_s1\preds_test.json" (echo ===== rf_small_bbbc_r_v5aug_640_s1 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small bbbc 640 5 1 _r_v5aug >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%"
set M5_DATA_ROOT=%M5_ROOT%\data& if not exist "%M5_ROOT%\results\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s1\predictions.json" ("%PY_RFDETR%" -u -m m5mal.eval.predict_split --run "%M5_ROOT%\results\rf_small_bbbc_r_v5aug_640_s1" --imgsz 640 --spec BBBC_r:val:VAL BBBC_r:samtest:SAMTEST BBBC:test:LCM --out "%M5_ROOT%\results\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s1" >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_bbbc_r_v5aug_640_s2\preds_test.json" (echo ===== rf_small_bbbc_r_v5aug_640_s2 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small bbbc 640 5 2 _r_v5aug >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%"
set M5_DATA_ROOT=%M5_ROOT%\data& if not exist "%M5_ROOT%\results\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s2\predictions.json" ("%PY_RFDETR%" -u -m m5mal.eval.predict_split --run "%M5_ROOT%\results\rf_small_bbbc_r_v5aug_640_s2" --imgsz 640 --spec BBBC_r:val:VAL BBBC_r:samtest:SAMTEST BBBC:test:LCM --out "%M5_ROOT%\results\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s2" >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_bbbc_r_v5aug_640_s3\preds_test.json" (echo ===== rf_small_bbbc_r_v5aug_640_s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small bbbc 640 5 3 _r_v5aug >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%"
set M5_DATA_ROOT=%M5_ROOT%\data& if not exist "%M5_ROOT%\results\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s3\predictions.json" ("%PY_RFDETR%" -u -m m5mal.eval.predict_split --run "%M5_ROOT%\results\rf_small_bbbc_r_v5aug_640_s3" --imgsz 640 --spec BBBC_r:val:VAL BBBC_r:samtest:SAMTEST BBBC:test:LCM --out "%M5_ROOT%\results\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s3" >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\rf_small_bbbc_r_v5aug_640_s4\preds_test.json" (echo ===== rf_small_bbbc_r_v5aug_640_s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_RFDETR%" -u m5_train.py rf_small bbbc 640 5 4 _r_v5aug >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%"
set M5_DATA_ROOT=%M5_ROOT%\data& if not exist "%M5_ROOT%\results\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s4\predictions.json" ("%PY_RFDETR%" -u -m m5mal.eval.predict_split --run "%M5_ROOT%\results\rf_small_bbbc_r_v5aug_640_s4" --imgsz 640 --spec BBBC_r:val:VAL BBBC_r:samtest:SAMTEST BBBC:test:LCM --out "%M5_ROOT%\results\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s4" >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s0\weights\last.pt" (echo ===== bbbcr_v5m_s0 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/bbbc_r_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 0 --name bbbcr_v5m_s0 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s0" bbbc_r_samtest.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%"
set M5_DATA_ROOT=%M5_REPO%_data& if not exist "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s0\predictions.json" ("%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s0" --protocol bbbc_r >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s1\weights\last.pt" (echo ===== bbbcr_v5m_s1 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/bbbc_r_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 1 --name bbbcr_v5m_s1 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s1" bbbc_r_samtest.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%"
set M5_DATA_ROOT=%M5_REPO%_data& if not exist "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s1\predictions.json" ("%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s1" --protocol bbbc_r >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s2\weights\last.pt" (echo ===== bbbcr_v5m_s2 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/bbbc_r_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 2 --name bbbcr_v5m_s2 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s2" bbbc_r_samtest.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%"
set M5_DATA_ROOT=%M5_REPO%_data& if not exist "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s2\predictions.json" ("%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s2" --protocol bbbc_r >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s3\weights\last.pt" (echo ===== bbbcr_v5m_s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/bbbc_r_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 3 --name bbbcr_v5m_s3 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s3" bbbc_r_samtest.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%"
set M5_DATA_ROOT=%M5_REPO%_data& if not exist "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s3\predictions.json" ("%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s3" --protocol bbbc_r >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_ROOT%\codamal\CodaMal"
if not exist "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s4\weights\last.pt" (echo ===== bbbcr_v5m_s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_CODAMAL%" -u train.py --data data/bbbc_r_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --project "%M5_ROOT%\results\codamal_repro" --exist-ok --batch-size 32 --seed 4 --name bbbcr_v5m_s4 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1 & "%PY_CODAMAL%" -u m5_v5_final.py "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s4" bbbc_r_samtest.yaml >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%"
set M5_DATA_ROOT=%M5_REPO%_data& if not exist "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s4\predictions.json" ("%PY_CODAMAL%" -u -m m5mal.eval.codamal_val "%M5_ROOT%\results\codamal_repro\bbbcr_v5m_s4" --protocol bbbc_r >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_bbbc_r_default_640_s0\predictions.json" (echo ===== v8s bbbc_r default s0 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py bbbc_r default 0 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_bbbc_r_default_640_s1\predictions.json" (echo ===== v8s bbbc_r default s1 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py bbbc_r default 1 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_bbbc_r_default_640_s2\predictions.json" (echo ===== v8s bbbc_r default s2 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py bbbc_r default 2 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_bbbc_r_default_640_s3\predictions.json" (echo ===== v8s bbbc_r default s3 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py bbbc_r default 3 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
cd /d "%M5_REPO%\revision\scripts"
if not exist "%M5_ROOT%\results\yolov8s_bbbc_r_default_640_s4\predictions.json" (echo ===== v8s bbbc_r default s4 %time% >> "%M5_ROOT%\logs\rev_train2.log" & "%PY_YOLOV8%" -u m5_v8s_rev.py bbbc_r default 4 >> "%M5_ROOT%\logs\rev_train2.log" 2>&1)
echo ===== TRAIN2 DONE %date% %time% >> "%M5_ROOT%\logs\rev_train2.log"
