"""Scale factors for cross-dataset tests, from TRAINING labels only (no test or validation annotations).

    python -m m5mal.eval.size_calib [--json out.json]

Detectors resize each image to a fixed input size, so what matters is the parasite size RELATIVE to the image.
For every training box we take sqrt(w * h) / long image side; the factor for applying a model trained on source S
to target T is  s = median_S / median_T,  i.e. target images are rescaled so that their parasites look as large,
relative to the image, as the parasites the model was trained on.

  M5 -> BBBC041 : source = M5 HCM 1000x train,  target = BBBC041 train
  BBBC041 -> M5 : source = BBBC041 train,       target = M5 LCM 1000x train
In practice the target statistic needs annotations (or a known magnification) for a handful of target images; any
labelled calibration images that are not used for testing will do.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from m5mal.paths import DATA_ROOT


def rel_sides(split_root: Path) -> np.ndarray:
    """sqrt(w*h)/long side for every box of a YOLO split folder (yolo/<NAME>/{images,labels}/<split>)."""
    out = []
    img_dir, lab_dir = split_root.parent.parent / "images" / split_root.name, split_root
    sizes = {}
    for lab in sorted(lab_dir.glob("*.txt")):
        rows = [r.split() for r in lab.read_text().splitlines() if len(r.split()) == 5]
        if not rows:
            continue
        stem = lab.stem
        if stem not in sizes:
            img = next(img_dir.glob(stem + ".*"))
            sizes[stem] = Image.open(img).size
        W, H = sizes[stem]
        for _, _, _, w, h in rows:
            out.append(np.sqrt(float(w) * W * float(h) * H) / max(W, H))
    return np.asarray(out)


def factors(root: Path = DATA_ROOT) -> dict:
    y = root / "yolo"
    med = {k: float(np.median(rel_sides(y / k / "labels" / "train"))) for k in ("HCM_1000x", "LCM_1000x", "BBBC")}
    return {"median_rel_side_train": med,
            "m5_to_bbbc": round(med["HCM_1000x"] / med["BBBC"], 2),
            "bbbc_to_m5": round(med["BBBC"] / med["LCM_1000x"], 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    f = factors()
    print(json.dumps(f, indent=1))
    if a.json:
        a.json.write_text(json.dumps(f, indent=1))
