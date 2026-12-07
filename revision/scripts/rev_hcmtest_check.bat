@echo off
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set M5_DATA_ROOT=%M5_ROOT%\data
cd /d "%M5_REPO%"
"%PY_RFDETR%" -u -m m5mal.eval.predict_split --run "%M5_ROOT%\results\rf_small_1000x_v5aug_640_s42" --imgsz 640 --split test --key HCM --out "%M5_ROOT%\results\revision\hcmtest_check\rf_small_1000x_v5aug_640_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.score --protocol m5_1000x "%M5_ROOT%\results\revision\hcmtest_check\rf_small_1000x_v5aug_640_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.score --protocol m5_1000x "%M5_ROOT%\results\rf_small_1000x_v5aug_640_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.predict_split --run "%M5_ROOT%\results\rf_small_1000x_1280_s42" --imgsz 1280 --split test --key HCM --out "%M5_ROOT%\results\revision\hcmtest_check\rf_small_1000x_1280_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.score --protocol m5_1000x "%M5_ROOT%\results\revision\hcmtest_check\rf_small_1000x_1280_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.score --protocol m5_1000x "%M5_ROOT%\results\rf_small_1000x_1280_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.predict_split --run "%M5_ROOT%\results\rf_small_1000x_512_s42" --imgsz 512 --split test --key HCM --out "%M5_ROOT%\results\revision\hcmtest_check\rf_small_1000x_512_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.score --protocol m5_1000x "%M5_ROOT%\results\revision\hcmtest_check\rf_small_1000x_512_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.score --protocol m5_1000x "%M5_ROOT%\results\rf_small_1000x_512_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.predict_split --run "%M5_ROOT%\results\rf_small_1000x_640_s42" --imgsz 640 --split test --key HCM --out "%M5_ROOT%\results\revision\hcmtest_check\rf_small_1000x_640_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.score --protocol m5_1000x "%M5_ROOT%\results\revision\hcmtest_check\rf_small_1000x_640_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
"%PY_RFDETR%" -u -m m5mal.eval.score --protocol m5_1000x "%M5_ROOT%\results\rf_small_1000x_640_s42" >> "%M5_ROOT%\logs\rev_hcmtest_check.log" 2>&1
echo CHECK DONE >> "%M5_ROOT%\logs\rev_hcmtest_check.log"
