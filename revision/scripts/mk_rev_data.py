"""Data for the revision experiments (run once, CPU only).
 a) CodaMal layout of the 400x LCM training images (needed by CodaMal's paired loader at 400x)
 b) BBBC041 re-split: official training images -> 80/10/10 train/val/same-acquisition test (seed 0);
    the official test set stays as the separate-acquisition test.  yolo/BBBC_r, coco/BBBC_r, codamal/Images/BBBC_r
 c) YOLOv5 data files for the oracle (official LCM labels), 400x transfer and BBBC_r runs."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json, random, shutil, sys
from pathlib import Path
sys.path.insert(0, _REPO)
from m5mal.data.common import link, mirror_for_codamal, names_block
from PIL import Image

D = Path(_os.path.join(_M5_ROOT, r"data")); Y = D / "yolo"; IM = D / "codamal" / "Images"
YAML_DIRS = [Path(_os.path.join(_M5_ROOT, r"codamal\CodaMal\data")), Path(_os.path.join(_M5_ROOT, r"repo_test_data\codamal\yaml"))]
NAMES = ("ring", "trophozoite", "schizont", "gametocyte")

# a) 400x LCM training images in CodaMal layout
n = mirror_for_codamal(Y / "LCM_400x", "train", IM / "LCM" / "train" / "400x"); print("LCM/train/400x labels:", n)

# b) BBBC041 re-split
src = [(sp, p) for sp in ("train", "val") for p in sorted((Y / "BBBC" / "images" / sp).iterdir())]
random.Random(0).shuffle(src)
n_val = n_te = round(0.1 * len(src))
parts = {"val": src[:n_val], "samtest": src[n_val:n_val + n_te], "train": src[n_val + n_te:]}
parts["test"] = [("test", p) for p in sorted((Y / "BBBC" / "images" / "test").iterdir())]
R = Y / "BBBC_r"
if R.exists(): shutil.rmtree(R)
for sp, items in parts.items():
    (R / "images" / sp).mkdir(parents=True); (R / "labels" / sp).mkdir(parents=True)
    for osp, p in items:
        link(p, R / "images" / sp / p.name)
        lab = Y / "BBBC" / "labels" / osp / (p.stem + ".txt")
        (R / "labels" / sp / lab.name).write_text(lab.read_text() if lab.exists() else "")
    print(f"BBBC_r {sp}: {len(items)} images")
(R / "data.yaml").write_text(f"path: {R.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/samtest\n" + names_block())
for sp in ("train", "val", "samtest"):
    mirror_for_codamal(R, sp, IM / "BBBC_r" / sp / "all")
# COCO copy for RF-DETR (categories as in the existing BBBC COCO set; valid = val, test = same-acquisition test)
cats = json.load(open(D / "coco" / "BBBC" / "train" / "_annotations.coco.json"))["categories"]
cid = {c["name"]: c["id"] for c in cats}
C = D / "coco" / "BBBC_r"
if C.exists(): shutil.rmtree(C)
for sp, csp in (("train", "train"), ("val", "valid"), ("samtest", "test")):
    (C / csp).mkdir(parents=True); imgs, anns = [], []
    for p in sorted((R / "images" / sp).iterdir()):
        link(p, C / csp / p.name); W, H = Image.open(p).size; iid = len(imgs) + 1
        imgs.append({"id": iid, "file_name": p.name, "width": W, "height": H})
        for line in (R / "labels" / sp / (p.stem + ".txt")).read_text().splitlines():
            q = line.split()
            if len(q) != 5: continue
            c, cx, cy, bw, bh = int(q[0]), *map(float, q[1:])
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": cid[NAMES[c]],
                         "bbox": [(cx - bw / 2) * W, (cy - bh / 2) * H, bw * W, bh * H], "area": bw * W * bh * H, "iscrowd": 0})
    json.dump({"images": imgs, "annotations": anns, "categories": cats}, open(C / csp / "_annotations.coco.json", "w"))
    print(f"coco/BBBC_r/{csp}: {len(imgs)} images, {len(anns)} boxes")

# c) YOLOv5 data files
p = IM.as_posix()
Y5 = {"m5_oracle_fair.yaml": f"path: {p}\ntrain:\n  - HCM/train/1000x\n  - LCM/train/1000x\nval: HCM/val/1000x\n",
      "m5_400x_xfer_fair.yaml": f"path: {p}\ntrain:\n  - HCM/train/400x\n  - LCMxfer/train/400x\nval: HCM/val/400x\n",
      "bbbc_r_fair.yaml": f"path: {p}\ntrain: BBBC_r/train/all\nval: BBBC_r/val/all\n",
      "bbbc_r_samtest.yaml": f"path: {p}\ntrain: BBBC_r/train/all\nval: BBBC_r/samtest/all\n"}
for d in YAML_DIRS:
    for k, v in Y5.items(): (d / k).write_text(v + names_block())
print("yaml written:", list(Y5))
