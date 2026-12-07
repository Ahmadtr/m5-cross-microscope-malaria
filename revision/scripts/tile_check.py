"""Check of the 2x2 tiling used for the BBBC041 -> M5 direction (Section 3.4): for each enlargement factor, count the
M5 1000x LCM test boxes that lie wholly inside at least one tile and clear (> 3 px) of that tile's interior edges, so a
detection of them is never dropped by the edge rule. 'strict' uses the label coordinates as they are; 'tol_1px' allows
a box to extend up to 1 px past the OUTER image border (7 labels do, by less than 1 px). Writes UTF-8 JSON.
Usage: python tile_check.py out.json"""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json, sys
from PIL import Image
sys.path.insert(0, _REPO)
from m5mal.paths import yolo_dataset
EDGE = 3
root = yolo_dataset("LCM_1000x"); out = {}
for scale in (1.18, 1.39, 1.6):
    n = 0; ok = {0.0: 0, 1.0: 0}; over = []; ov_x = []; ov_y = []
    for lab in sorted((root / "labels" / "test").glob("*.txt")):
        img = next((root / "images" / "test").glob(lab.stem + ".*")); w, h = Image.open(img).size
        tw, th = int(round(w / scale)), int(round(h / scale)); ov_x.append(2 * tw - w); ov_y.append(2 * th - h)
        for r in lab.read_text().split("\n"):
            q = r.split()
            if len(q) != 5:
                continue
            cx, cy, bw, bh = (float(v) for v in q[1:])
            x0, y0, x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
            n += 1; over.append(max(0.0, -x0, -y0, x1 - w, y1 - h))
            for tol in ok:
                good = False
                for tx in (0, w - tw):
                    for ty in (0, h - th):
                        lo_x = tx - (tol if tx == 0 else 0); hi_x = tx + tw + (tol if tx + tw == w else 0)
                        lo_y = ty - (tol if ty == 0 else 0); hi_y = ty + th + (tol if ty + th == h else 0)
                        inside = x0 >= lo_x and y0 >= lo_y and x1 <= hi_x and y1 <= hi_y
                        clear = ((tx == 0 or x0 > tx + EDGE) and (tx + tw == w or x1 < tx + tw - EDGE) and
                                 (ty == 0 or y0 > ty + EDGE) and (ty + th == h or y1 < ty + th - EDGE))
                        good = good or (inside and clear)
                ok[tol] += good
    out[str(scale)] = {"boxes": n, "inside_and_clear_strict": ok[0.0], "inside_and_clear_tol_1px": ok[1.0],
                       "labels_past_image_border": sum(o > 0 for o in over), "max_px_past_border": round(max(over), 3),
                       "overlap_x_px": [min(ov_x), max(ov_x)], "overlap_y_px": [min(ov_y), max(ov_y)]}
    print(scale, out[str(scale)])
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
