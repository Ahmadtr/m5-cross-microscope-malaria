import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
# YOLOv8s for the revision. Usage: python m5_v8s_rev.py <m5|bbbc_r> <default|v5aug> <seed>
#   m5     : train on M5 HCM 1000x (val = HCM val), dump HCM and LCM test detections (keys HCM, LCM)
#   bbbc_r : train on the BBBC041 80% split (val = 10% split), dump VAL, SAMTEST (10% same-acquisition test), LCM (official test)
#   default: Ultralytics defaults (as for the BBBC041 baseline); v5aug: CodaMal's YOLOv5 augmentation (config.yaml):
#            mosaic 0.5, mixup 0.5, flips 0.5, HSV 0.015/0.7/0.4, translate 0.1, no scale/rotation; mosaic kept to the end
import sys, json, numpy as np
from pathlib import Path
from ultralytics import YOLO
ROOT = Path(_M5_ROOT); Y = ROOT / 'data' / 'yolo'
V5AUG = dict(mosaic=0.5, mixup=0.5, flipud=0.5, fliplr=0.5, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, translate=0.1, scale=0.0,
             degrees=0.0, shear=0.0, perspective=0.0, copy_paste=0.0, close_mosaic=0)
if __name__ == '__main__':
    target, aug, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    data = Y / ('HCM_1000x' if target == 'm5' else 'BBBC_r') / 'data.yaml'
    OUT = ROOT / 'results' / f'yolov8s_{target}_{aug}_640_s{seed}'; OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / 'train' / 'weights' / 'best.pt').exists():
        YOLO('yolov8s.pt').train(data=str(data), imgsz=640, epochs=100, patience=30, batch=16, workers=4, seed=seed, deterministic=True,
                                 project=str(OUT), name='train', exist_ok=True, plots=False, **(V5AUG if aug == 'v5aug' else {}))
    m = YOLO(str(OUT / 'train' / 'weights' / 'best.pt')); res = {}
    splits = [('HCM', Y / 'HCM_1000x' / 'images' / 'test'), ('LCM', Y / 'LCM_1000x' / 'images' / 'test')] if target == 'm5' else \
             [('VAL', Y / 'BBBC_r' / 'images' / 'val'), ('SAMTEST', Y / 'BBBC_r' / 'images' / 'samtest'), ('LCM', Y / 'BBBC' / 'images' / 'test')]
    for key, d in splits:
        res[key] = {}
        for p in sorted(d.iterdir()):
            r = m.predict(str(p), imgsz=640, conf=0.001, iou=0.7, max_det=300, device=0, verbose=False)[0]
            res[key][p.name] = np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()].round(2).tolist()
        print(f'dumped {key}: {len(res[key])}', flush=True)
    json.dump(res, open(OUT / 'predictions.json', 'w')); print('DONE', flush=True)
