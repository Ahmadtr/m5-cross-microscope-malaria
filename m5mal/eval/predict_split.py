"""Save RF-DETR detections of an existing checkpoint on any split, e.g. expensive-microscope VALIDATION images.

    python -m m5mal.eval.predict_split --run RESULTS/rf_small_1000x_1280_s42 --imgsz 1280 \
        --dataset HCM_1000x --split val --key HCMVAL --out RESULTS/revision/hcmval/rf_small_1000x_1280_s42

Used to answer "which configuration would a selection on expensive-microscope validation data alone pick?":
every candidate is scored on HCM validation images (never on a test set) with
``python -m m5mal.eval.score --protocol m5_1000x_hcmval OUT_DIR``.
Images are square-padded when the run was trained on m5mal.aug.v5aug data (run name contains 'v5aug').
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from m5mal.paths import yolo_dataset
from m5mal.train.rfdetr_run import pad_square


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--dataset", default="HCM_1000x")
    ap.add_argument("--split", default="val")
    ap.add_argument("--key", default="HCMVAL")
    ap.add_argument("--spec", nargs="+", help="several DATASET:SPLIT:KEY entries written to one predictions.json "
                    "(overrides --dataset/--split/--key), e.g. BBBC_r:val:VAL BBBC_r:samtest:SAMTEST BBBC:test:LCM")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    import rfdetr
    model = rfdetr.RFDETRSmall(pretrain_weights=str(a.run / "train" / "checkpoint_best_total.pth"), num_classes=4,
                               resolution=a.imgsz)
    pad = "v5aug" in a.run.name
    specs = [s.split(":") for s in a.spec] if a.spec else [(a.dataset, a.split, a.key)]
    res = {}
    for ds, split, key in specs:
        out = res[key] = {}
        for p in sorted((yolo_dataset(ds) / "images" / split).iterdir()):
            im = Image.open(p).convert("RGB")
            d = model.predict(pad_square(im) if pad else im, threshold=0.001)
            out[p.name] = np.c_[np.asarray(d.xyxy).reshape(-1, 4), np.asarray(d.confidence).reshape(-1),
                                np.asarray(d.class_id).reshape(-1)].round(2).tolist()
        print(f"{key} ({ds}/{split}): {len(out)} images", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "predictions.json").write_text(json.dumps(res))
    print(f"saved -> {a.out / 'predictions.json'}")


if __name__ == "__main__":
    main()
