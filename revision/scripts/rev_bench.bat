@echo off
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set YOLOv5_AUTOINSTALL=False
set YOLOV5_CONFIG_DIR=D:\Ahmad Tarawneh\M5_Malaria_DG\models\yolov5cfg
set M5_CODAMAL_DIR=D:\Ahmad Tarawneh\M5_Malaria_DG\repo_test\third_party\codamal\CodaMal
echo ===== BENCH queued %date% %time% >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log"
:wait
tasklist /FI "PID eq 20932" | find "20932" >nul
if not errorlevel 1 ( ping -n 31 127.0.0.1 >nul & goto wait )
echo ===== BENCH start %date% %time% >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log"
cd /d "D:\Ahmad Tarawneh\M5_Malaria_DG\code"
echo ===== YOLOv5m %time% >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log" & "D:\Ahmad Tarawneh\M5_Malaria_DG\envs\codamal\Scripts\python.exe" -u "D:\Ahmad Tarawneh\M5_Malaria_DG\code\bench_eff.py" yolov5 "D:\Ahmad Tarawneh\M5_Malaria_DG\results\codamal_repro\base_fair_s1\weights\best.pt" "YOLOv5m" >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log" 2>&1
echo ===== CodaMal %time% >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log" & "D:\Ahmad Tarawneh\M5_Malaria_DG\envs\codamal\Scripts\python.exe" -u "D:\Ahmad Tarawneh\M5_Malaria_DG\code\bench_eff.py" yolov5 "D:\Ahmad Tarawneh\M5_Malaria_DG\results\codamal_repro\codamal_ep_s0_bs16\weights\epoch44.pt" "CodaMal" >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log" 2>&1
echo ===== YOLOv8s %time% >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log" & "D:\Ahmad Tarawneh\envs\amoeba\python.exe" -u "D:\Ahmad Tarawneh\M5_Malaria_DG\code\bench_eff.py" yolov8 "D:\Ahmad Tarawneh\M5_Malaria_DG\results\yolov8s_m5_default_640_s0\train\weights\best.pt" "YOLOv8s" >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log" 2>&1
echo ===== RF-DETR Small %time% >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log" & "D:\Ahmad Tarawneh\Amoeba_TrainingFree\envs\rfdetr\Scripts\python.exe" -u "D:\Ahmad Tarawneh\M5_Malaria_DG\code\bench_eff.py" rfdetr "D:\Ahmad Tarawneh\M5_Malaria_DG\results\rf_small_1000x_v5aug_640_s42\train\checkpoint_best_total.pth" "RF-DETR Small" >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log" 2>&1
echo ===== BENCH DONE %date% %time% >> "D:\Ahmad Tarawneh\M5_Malaria_DG\logs\rev_bench.log"
