"""Per-slide inventory of the M5 1000x splits (images and boxes per stage), to plan a slide-held-out validation set.
Read-only. Prints a table and writes results/revision/slide_inventory.json."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json, re
from collections import defaultdict
from pathlib import Path
R = Path(_M5_ROOT); Y = R / "data" / "yolo"
NAMES = ["ring", "troph", "schiz", "gamet"]
inv = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0, 0]))  # slide -> split -> [n_img, ring, troph, schiz, gamet]
for ds, split in (("HCM_1000x", "train"), ("HCM_1000x", "val"), ("HCM_1000x", "test"), ("LCM_1000x_xfer", "train")):
    for lab in (Y / ds / "labels" / split).glob("*.txt"):
        m = re.search(r"_(CM\d+)_", lab.name)
        if not m:
            continue
        key = f"{ds}:{split}"; row = inv[m.group(1)][key]; row[0] += 1
        for line in lab.read_text().splitlines():
            if line.strip():
                row[1 + int(float(line.split()[0]))] += 1
slides = sorted(inv, key=lambda s: int(s[2:]))
cols = ["HCM_1000x:train", "LCM_1000x_xfer:train", "HCM_1000x:val", "HCM_1000x:test"]
print("slide  " + "  ".join(f"{c:>34s}" for c in cols))
for s in slides:
    print(f"{s:6s} " + "  ".join(f"{inv[s][c][0]:4d} img r{inv[s][c][1]:4d} t{inv[s][c][2]:4d} s{inv[s][c][3]:3d} g{inv[s][c][4]:3d}" for c in cols))
tot = {c: [sum(inv[s][c][i] for s in slides) for i in range(5)] for c in cols}
print("TOTAL  " + "  ".join(f"{tot[c][0]:4d} img r{tot[c][1]:4d} t{tot[c][2]:4d} s{tot[c][3]:3d} g{tot[c][4]:3d}" for c in cols))
(R / "results" / "revision" / "slide_inventory.json").write_text(json.dumps({s: dict(inv[s]) for s in slides}, indent=1))
