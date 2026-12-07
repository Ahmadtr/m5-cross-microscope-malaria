"""CodaMal paired loader at 400x with fix 4 (CPU): build the dataset and draw items, incl. unpaired/empty-pair fields."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import sys, os, yaml
from pathlib import Path
C = Path(_os.path.join(_M5_ROOT, r"codamal\CodaMal")); sys.path.insert(0, str(C)); os.chdir(C)
from utils.dataloaders_contrastive import LoadImagesAndLabels
hyp = yaml.safe_load(open(C / "config.yaml"))
P = _os.path.join(_M5_ROOT, r"data\codamal\Images\HCM\train\400x")
ds = LoadImagesAndLabels(P, img_size=640, batch_size=16, augment=True, hyp=hyp, stride=32, prefix="check: ")
same = sum(h == l for h, l in zip(ds.im_files, ds.im_files_lcm)); print("HCM images", len(ds.im_files), "| own-pair fallback", same)
import random
idx = [i for i, (h, l) in enumerate(zip(ds.im_files, ds.im_files_lcm)) if h == l][:3] + [i for i, (h, l) in enumerate(zip(ds.im_files, ds.im_files_lcm)) if h != l][:3]
for i in idx:
    out = ds[i]; print("item", i, "ok, parts:", len(out), [getattr(o, "shape", type(o).__name__) for o in out][:6])
P1 = _os.path.join(_M5_ROOT, r"data\codamal\Images\HCM\train\1000x")
ds1 = LoadImagesAndLabels(P1, img_size=640, batch_size=16, augment=False, hyp=hyp, stride=32, prefix="check1000: ")
print("1000x fallback count (must be 0):", sum(h == l for h, l in zip(ds1.im_files, ds1.im_files_lcm)))
