"""Read-only data facts for the revision (CPU only):
(1) where the boxes dropped during VOC conversion came from (same rules as m5mal.data.m5: clip to image, drop < 2 px);
(2) largest parasite box side in the M5 1000x LCM test set (for the tile-overlap statement);
(3) stage counts per split for M5 (1000x, 400x) and BBBC041 (new 80/10/10 split + official test);
(4) median box side (sqrt(w*h), pixels) on the M5 test sets per microscope and magnification (Section 3.1);
(5) LCM training images with transferred labels and the official LCM training boxes inside them (Section 4.4);
(6) 2x2 tile overlap per test-image size at the BBBC041 -> M5 enlargement factors (Section 3.4).
Writes results/revision/data_facts.json."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json, sys, collections, xml.etree.ElementTree as ET
from pathlib import Path
R = Path(_M5_ROOT); D = R / "data"
sys.path.insert(0, _REPO)
from m5mal.data.common import CLASSES, clip_box
out = {"dropped": collections.Counter(), "inverted": collections.Counter()}
for mic in ("HCM", "LCM"):
    for sp in ("train", "val", "test"):
        for mag in ("400x", "1000x"):
            adir, idir = D / "m5" / "Annotations" / mic / sp / mag, D / "m5" / "Images" / mic / sp / mag
            if not adir.is_dir() or not idir.is_dir():
                continue
            stems = {p.stem for p in idir.iterdir()}
            for x in adir.glob("*.xml"):
                if x.stem not in stems:
                    continue
                r = ET.parse(x).getroot(); s = r.find("size"); w, h = int(s.find("width").text), int(s.find("height").text)
                for o in r.findall("object"):
                    b = o.find("bndbox"); x0, y0, x1, y1 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
                    if x1 < x0 or y1 < y0:
                        out["inverted"][f"{mic}/{sp}/{mag}"] += 1
                    if clip_box(x0, y0, x1, y1, w, h) is None:
                        out["dropped"][f"{mic}/{sp}/{mag}"] += 1
out = {k: dict(v) for k, v in out.items()}
print("dropped boxes by microscope/split/magnification:", out["dropped"], "total", sum(out["dropped"].values()))
print("inverted boxes:", out["inverted"], "total", sum(out["inverted"].values()))


def counts(ds, split):
    c = collections.Counter(); mx = 0; n = 0
    lab = D / "yolo" / ds / "labels" / split
    from PIL import Image
    for img in (D / "yolo" / ds / "images" / split).iterdir():
        n += 1
        f = lab / (img.stem + ".txt")
        if not f.exists():
            continue
        W, H = Image.open(img).size
        for line in f.read_text().splitlines():
            if line.strip():
                k, cx, cy, bw, bh = map(float, line.split()); c[CLASSES[int(k)]] += 1; mx = max(mx, bw * W, bh * H)
    return n, dict(c), round(mx)


out["stage_counts"] = {}
for ds, sp in (("HCM_1000x", "train"), ("HCM_1000x", "val"), ("HCM_1000x", "test"), ("LCM_1000x", "test"), ("LCM_1000x", "train"),
               ("HCM_400x", "train"), ("HCM_400x", "val"), ("LCM_400x", "test"),
               ("BBBC_r", "train"), ("BBBC_r", "val"), ("BBBC_r", "samtest"), ("BBBC", "test")):
    n, c, mx = counts(ds, sp)
    out["stage_counts"][f"{ds}/{sp}"] = {"images": n, **c, "max_box_side_px": mx}
    print(f"{ds}/{sp}: {n} images  {c}  max box side {mx}px")
def boxes(ds, split):
    """{image stem: [(w, h) in pixels]} for a prepared YOLO split; unreadable images (one empty LCM 400x file) are skipped."""
    from PIL import Image
    res = {}
    for f in sorted((D / "yolo" / ds / "labels" / split).glob("*.txt")):
        imgs = list((D / "yolo" / ds / "images" / split).glob(f.stem + ".*"))
        try:
            W, H = Image.open(imgs[0]).size
        except Exception:
            continue
        res[f.stem] = [(float(q[3]) * W, float(q[4]) * H) for q in (l.split() for l in f.read_text().splitlines()) if len(q) == 5]
    return res


import statistics
out["median_box_side_px"] = {}
for ds in ("HCM_1000x", "LCM_1000x", "HCM_400x", "LCM_400x"):
    sides = [(bw * bh) ** 0.5 for v in boxes(ds, "test").values() for bw, bh in v]
    out["median_box_side_px"][f"{ds}/test"] = round(statistics.median(sides), 1)
print("median box side (sqrt(wh)) on the test sets:", out["median_box_side_px"])

out["label_transfer"] = {}
for mag in ("1000x", "400x"):
    xf, off = boxes(f"LCM_{mag}_xfer", "train"), boxes(f"LCM_{mag}", "train")
    out["label_transfer"][mag] = {
        "images_with_transferred_labels": len(xf), "transferred_boxes": sum(map(len, xf.values())),
        "official_train_images": len(off), "official_train_boxes": sum(map(len, off.values())),
        "official_boxes_in_registered_images": sum(len(off[k]) for k in off if k in xf)}
print("label transfer:", out["label_transfer"])

from PIL import Image
sizes = collections.Counter(Image.open(p).size for p in (D / "yolo" / "LCM_1000x" / "images" / "test").iterdir())
out["tile_overlap_px"] = {}
for s in (1.18, 1.39, 1.6):
    ox = [2 * round(w / s) - w for w, h in sizes]; oy = [2 * round(h / s) - h for w, h in sizes]
    out["tile_overlap_px"][str(s)] = {"horizontal": [min(ox), max(ox)], "vertical": [min(oy), max(oy)], "image_sizes": len(sizes)}
print("tile overlap over all LCM 1000x test image sizes:", out["tile_overlap_px"])
(R / "results" / "revision" / "data_facts.json").write_text(json.dumps(out, indent=1))
