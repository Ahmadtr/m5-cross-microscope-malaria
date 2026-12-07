import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
# M5 baselines: train on HCM (labelled) at one magnification, dump raw detections on HCM test and LCM test.
# Usage: python m5_train.py yolo11n|rf_small <mag e.g. 1000x> <imgsz> <epochs> [seed]
import sys, os, json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(_M5_ROOT); D = ROOT / 'data'


def dump(predict, mag, out):
    res = {}
    pairs = [('LCM', D / 'yolo' / 'BBBC' / 'images' / 'test')] if mag == 'bbbc' else [(m_, D / 'yolo' / f'{m_}_{mag}' / 'images' / 'test') for m_ in ('HCM', 'LCM')]
    for mic, idir in pairs:
        res[mic] = {p.name: predict(p) for p in sorted(idir.iterdir())}
        print(f'dumped {mic} test: {len(res[mic])} images', flush=True)
    json.dump(res, open(out, 'w'))


if __name__ == '__main__':
    model, mag, imgsz, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 42
    dt = sys.argv[6] if len(sys.argv) > 6 else ''  # training-data variant suffix, e.g. _lcmaug2
    tag = f'{model}_{mag}{dt}_{imgsz}_s{seed}'; OUT = ROOT / 'results' / tag; OUT.mkdir(parents=True, exist_ok=True)
    print('run', tag, flush=True)
    if model == 'yolo11n':
        from ultralytics import YOLO
        YOLO('yolo11n.pt').train(data=str(D / 'yolo' / f'HCM_{mag}{dt}' / 'data.yaml'), imgsz=imgsz, epochs=epochs, patience=30, batch=8,
                                 workers=8, seed=seed, deterministic=True, project=str(OUT), name='train', exist_ok=True, plots=True)
        m = YOLO(str(OUT / 'train' / 'weights' / 'best.pt'))
        pr = lambda p: (lambda r: np.c_[r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()].round(2).tolist())(
            m.predict(str(p), imgsz=imgsz, conf=0.001, iou=0.7, max_det=300, device=0, verbose=False)[0])
    else:
        import rfdetr
        rfdetr.RFDETRSmall(resolution=imgsz).train(dataset_dir=str(D / 'coco' / (f'BBBC{dt}' if mag == 'bbbc' else f'HCM_{mag}{dt}')), epochs=epochs, batch_size=2, grad_accum_steps=8,
                                                  lr=1e-4, seed=seed, output_dir=str(OUT / 'train'))
        def prep(p):  # square-pad (grey, bottom/right) when trained on letterboxed YOLOv5-style data; boxes stay in original coords
            im = Image.open(p).convert('RGB')
            if 'v5aug' not in dt: return im
            s = max(im.size); c = Image.new('RGB', (s, s), (114, 114, 114)); c.paste(im, (0, 0)); return c
        m = rfdetr.RFDETRSmall(pretrain_weights=str(OUT / 'train' / 'checkpoint_best_total.pth'), num_classes=4, resolution=imgsz)
        pr = lambda p: (lambda d: np.c_[np.asarray(d.xyxy).reshape(-1, 4), np.asarray(d.confidence).reshape(-1), np.asarray(d.class_id).reshape(-1)].round(2).tolist())(
            m.predict(prep(p), threshold=0.001))
    dump(pr, mag, OUT / 'preds_test.json'); print('DONE', flush=True)
