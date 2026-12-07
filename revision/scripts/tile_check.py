"""Tile geometry check for size-matched inference (scale > 1): tile size, overlap, and whether every reference box lies
fully inside at least one 2x2 tile without touching that tile's interior edges (3-px rule of cross_dataset.run_scaled)."""
import json, sys
import numpy as np
from PIL import Image
from m5mal.paths import yolo_dataset
EDGE = 3
root = yolo_dataset("LCM_1000x")
res = {}
for scale in (1.18, 1.39, 1.6):
    n = ok = 0; geo = set(); worst_margin = []
    for lab in sorted((root / "labels" / "test").glob("*.txt")):
        img = next((root / "images" / "test").glob(lab.stem + ".*")); w, h = Image.open(img).size
        tw, th = int(round(w / scale)), int(round(h / scale)); geo.add((w, h, tw, th, 2 * tw - w, 2 * th - h))
        for r in lab.read_text().split("\n"):
            q = r.split()
            if len(q) != 5: continue
            cx, cy, bw, bh = (float(v) for v in q[1:])
            x0, y0, x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
            n += 1; good = False
            for tx in (0, w - tw):
                for ty in (0, h - th):
                    inside = x0 >= tx and y0 >= ty and x1 <= tx + tw and y1 <= ty + th
                    clear = ((tx == 0 or x0 > tx + EDGE) and (tx + tw == w or x1 < tx + tw - EDGE) and
                             (ty == 0 or y0 > ty + EDGE) and (ty + th == h or y1 < ty + th - EDGE))
                    good |= inside and clear
            ok += good
    g = sorted(geo)
    res[scale] = {"boxes": n, "fully_inside_one_tile_clear_of_interior_edges": ok, "fraction": round(ok / n, 4),
                  "geometries(w,h,tile_w,tile_h,overlap_x,overlap_y)": g[:5], "n_geometries": len(g)}
print(json.dumps(res, indent=1))
