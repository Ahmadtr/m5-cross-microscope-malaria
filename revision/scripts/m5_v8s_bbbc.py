import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
# YOLOv8s on BBBC041 (the strongest published BBBC041 detector, MalariAI 2026), ultralytics defaults at 640,
# best.pt chosen on BBBC val (fair). Dumps predictions on val (same camera) and official test (other camera) for scoring with m5_eval_v5.
import sys, json, numpy as np
from pathlib import Path
from ultralytics import YOLO
ROOT = Path(_M5_ROOT); Y = ROOT / 'data' / 'yolo' / 'BBBC'
if __name__ == '__main__':
    seed = int(sys.argv[1]); OUT = ROOT / 'results' / f'yolov8s_bbbc_640_s{seed}'; OUT.mkdir(parents=True, exist_ok=True)
    YOLO('yolov8s.pt').train(data=str(Y / 'data.yaml'), imgsz=640, epochs=100, patience=30, batch=16, workers=4, seed=seed,
                             deterministic=True, project=str(OUT), name='train', exist_ok=True, plots=False)
    m = YOLO(str(OUT / 'train' / 'weights' / 'best.pt')); res = {}
    for key, sp in (('VAL', 'val'), ('LCM', 'test')):
        res[key] = {}
        for p in sorted((Y / 'images' / sp).iterdir()):
            r = m.predict(str(p), imgsz=640, conf=0.001, iou=0.7, max_det=300, device=0, verbose=False)[0]
            res[key][p.name] = np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()].round(2).tolist()
        print(f'dumped {sp}: {len(res[key])}', flush=True)
    json.dump(res, open(OUT / 'preds_test.json', 'w')); print('DONE', flush=True)
