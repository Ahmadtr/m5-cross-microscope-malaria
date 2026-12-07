"""Re-derive facts quoted in Sections 3.1, 4.4 and 5.2 from the prepared datasets (audit before submission):
median box side per microscope and magnification (test sets), the number of official LCM training boxes in the
registered pairs, and the number of LCM training images with transferred labels at each magnification."""
import statistics as st, sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, r"D:\Ahmad Tarawneh\M5_Malaria_DG\repo_test")
from m5mal.paths import yolo_dataset


def boxes(ds, split):
    root = yolo_dataset(ds); out = {}
    for lab in sorted((root / "labels" / split).glob("*.txt")):
        imgs = list((root / "images" / split).glob(lab.stem + ".*"))
        if not imgs:
            continue
        try:
            w, h = Image.open(imgs[0]).size
        except Exception:  # the one empty LCM 400x file in the public release
            continue
        out[lab.stem] = [(float(q[3]) * w, float(q[4]) * h) for q in (r.split() for r in lab.read_text().split("\n")) if len(q) == 5]
    return out


for ds in ("HCM_1000x", "LCM_1000x", "HCM_400x", "LCM_400x"):
    b = boxes(ds, "test")
    side_mean = [(bw + bh) / 2 for v in b.values() for bw, bh in v]
    side_geo = [(bw * bh) ** 0.5 for v in b.values() for bw, bh in v]
    side_max = [max(bw, bh) for v in b.values() for bw, bh in v]
    print(f"{ds:10s} test: {sum(len(v) for v in b.values())} boxes, median side (w+h)/2 {st.median(side_mean):.0f}, "
          f"sqrt(wh) {st.median(side_geo):.0f}, max(w,h) {st.median(side_max):.0f} px")
for mag in ("1000x", "400x"):
    xd = f"LCM_{mag}_xfer"
    xfer = boxes(xd, "train") if (yolo_dataset(xd) / "labels" / "train").exists() else None
    off = boxes(f"LCM_{mag}", "train")
    if xfer is None:
        print(mag, "no transferred-label dataset found under", yolo_dataset(xd)); continue
    reg = set(xfer)
    print(f"{mag}: transferred-label LCM images {len(reg)}, transferred boxes {sum(len(v) for v in xfer.values())}; "
          f"official LCM train images {len(off)} with {sum(len(v) for v in off.values())} boxes, "
          f"of which in registered images {sum(len(off[k]) for k in off if k in reg)}")
