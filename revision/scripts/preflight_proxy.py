"""CPU preflight for the proxy selection: load 2 RF-DETR checkpoints (one padded v5aug, one plain), predict 3 proxy
images each exactly as predict_split does, then run rev_proxy_score.py on the result (missing images expected)."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json, os, subprocess, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, _REPO)
from pathlib import Path
import numpy as np
from PIL import Image
import rfdetr
from m5mal.paths import yolo_dataset
from m5mal.train.rfdetr_run import pad_square
R = Path(_M5_ROOT); PF = R / "results" / "revision" / "proxy_pf"
imgs = sorted((yolo_dataset("LCM_1000x_xfer") / "images" / "train").iterdir())
print("proxy images:", len(imgs), "dataset dir:", yolo_dataset("LCM_1000x_xfer"))
for run, sz in (("rf_small_1000x_512_s42", 512), ("rf_small_1000x_v5aug_640_s1", 640)):
    m = rfdetr.RFDETRSmall(pretrain_weights=str(R / "results" / run / "train" / "checkpoint_best_total.pth"), num_classes=4, resolution=sz)
    pad = "v5aug" in run; out = {}
    for p in imgs[:3]:
        im = Image.open(p).convert("RGB")
        d = m.predict(pad_square(im) if pad else im, threshold=0.001)
        out[p.name] = np.c_[np.asarray(d.xyxy).reshape(-1, 4), np.asarray(d.confidence).reshape(-1), np.asarray(d.class_id).reshape(-1)].round(2).tolist()
        b = np.asarray(out[p.name]); print(run, p.name[:40], "boxes", len(b), "max conf", b[:, 4].max() if len(b) else None, "x range", (b[:, 0].min(), b[:, 2].max()) if len(b) else None, "img", im.size)
    (PF / run).mkdir(parents=True, exist_ok=True)
    (PF / run / "predictions.json").write_text(json.dumps({"PROXY": out}))
subprocess.run([sys.executable, str(R / "code" / "rev_proxy_score.py"), str(PF), str(PF / "scores_pf.json")], check=True)
print("PREFLIGHT OK")
