"""Read-only data facts for the revision (CPU only):
(1) where the boxes dropped during VOC conversion came from (same rules as m5mal.data.m5: clip to image, drop < 2 px);
(2) largest parasite box side in the M5 1000x LCM test set (for the tile-overlap statement);
(3) stage counts per split for M5 (1000x, 400x) and BBBC041 (new 80/10/10 split + official test).
Writes results/revision/data_facts.json."""
import json, sys, collections, xml.etree.ElementTree as ET
from pathlib import Path
R = Path(r"D:\Ahmad Tarawneh\M5_Malaria_DG"); D = R / "data"
sys.path.insert(0, str(R / "repo_test"))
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
(R / "results" / "revision" / "data_facts.json").write_text(json.dumps(out, indent=1))
