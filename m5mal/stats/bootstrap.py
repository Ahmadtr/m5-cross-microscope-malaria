"""Test-set uncertainty by resampling TEST IMAGES or whole SLIDES, with the models fixed.

    python -m m5mal.stats.bootstrap --protocol m5_1000x --key LCM --unit slide \
        --a "RF-DETR=RUNS/rf_small_1000x_v5aug_640_s*" --b "YOLOv5m=RUNS/codamal_repro/base_fair_s*" --json out.json

Seed-level tests (m5mal.stats.compare) capture training variance only. Here every run's detections are matched to
the ground truth once per image (matching never crosses images, so this is exact), and the split is resampled with
replacement: individual images (--unit image) or all images of a slide together (--unit slide; M5 file names carry the
slide id 'CMnn'). In each resample the AP of every run is recomputed with the CodaMal-compatible metric
(m5mal.eval.metric), each method is the mean over its runs (seeds), and the difference A - B is recorded.
Reported: the full-data value, the 95% percentile interval, and the share of resamples with A > B, for
  * mAP over the four stages (the paper's metric: mean over the stages PRESENT in the resample; the number of
    resamples in which a stage is absent is reported, because the set of averaged stages then changes),
  * mAP over ring and trophozoite (present in every resample),
  * AP of each stage (computed only in resamples that contain that stage).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

from m5mal.data.yolo_io import load_split
from m5mal.eval.metric import CLASS_NAMES, ap_per_class, match_predictions, postprocess
from m5mal.eval.score import PROTOCOLS, load_predictions
from m5mal.paths import yolo_dataset


def slide_of(image_id: str) -> str:
    m = re.search(r"_(CM\d+)_", image_id)
    return m.group(1) if m else image_id


def per_image(preds: dict, gt: dict) -> dict:
    out = {}
    for iid, g in gt.items():
        det = postprocess(preds.get(iid, []))
        out[iid] = (match_predictions(det, g).astype(float), det[:, 4], det[:, 5], g[:, 0])
    return out


def stage_ap(stats: dict, ids) -> dict:
    tp, conf, pc, gc = (np.concatenate([stats[i][j] for i in ids]) for j in range(4))
    classes, ap, _, _ = ap_per_class(tp, conf, pc, gc)
    return {int(c): float(a) for c, a in zip(classes, ap)}


def summarize(apd: dict) -> dict:
    v = {f"AP_{CLASS_NAMES[c]}": 100 * a for c, a in apd.items()}
    v["mAP4"] = 100 * float(np.mean(list(apd.values())))
    rt = [apd[c] for c in (0, 1) if c in apd]
    v["mAP_ring_troph"] = 100 * float(np.mean(rt)) if rt else np.nan
    return v


def method_value(stats_list, ids) -> dict:
    per_run = [summarize(stage_ap(s, ids)) for s in stats_list]
    keys = set().union(*per_run)
    return {k: float(np.mean([r[k] for r in per_run if k in r])) for k in keys}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", required=True, choices=PROTOCOLS)
    ap.add_argument("--key", required=True, help="split key, e.g. LCM")
    ap.add_argument("--a", required=True, help='"Label=glob of run dirs"')
    ap.add_argument("--b", help='"Label=glob of run dirs" (omit for a one-method interval)')
    ap.add_argument("--unit", choices=("image", "slide"), default="image")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    ds, split, _ = PROTOCOLS[a.protocol][a.key]
    gt = load_split(yolo_dataset(ds), split)
    methods = {}
    for spec in [a.a] + ([a.b] if a.b else []):
        label, pat = spec.split("=", 1)
        runs = sorted(p for p in glob.glob(pat) if Path(p).is_dir())
        methods[label] = ([per_image(load_predictions(Path(r))[a.key], gt) for r in runs], runs)
    ids = sorted(gt)
    groups = {}
    for i in ids:
        groups.setdefault(slide_of(i) if a.unit == "slide" else i, []).append(i)
    units = sorted(groups)
    rng = np.random.default_rng(a.seed)
    labels = list(methods)
    full = {m: method_value(methods[m][0], ids) for m in labels}
    draws = {m: [] for m in labels}
    absent = {c: 0 for c in CLASS_NAMES}
    for _ in range(a.B):
        pick = rng.choice(len(units), len(units), replace=True)
        sample = [i for u in pick for i in groups[units[u]]]
        # duplicated images are distinct draws: give them unique keys
        for m in labels:
            stats_list = methods[m][0]
            dup = [{f"{i}#{k}": s[i] for k, i in enumerate(sample)} for s in stats_list]
            draws[m].append(method_value(dup, list(dup[0])))
        present = {int(c) for i in sample for c in methods[labels[0]][0][0][i][3]}
        for c, n in enumerate(CLASS_NAMES):
            absent[n] += c not in present
    keys = ["mAP4", "mAP_ring_troph"] + [f"AP_{n}" for n in CLASS_NAMES]
    out = {"unit": a.unit, "B": a.B, "n_units": len(units), "n_images": len(ids),
           "resamples_missing_stage": absent, "methods": {m: methods[m][1] for m in labels}, "results": {}}
    for k in keys:
        row = {}
        for m in labels:
            v = np.array([d.get(k, np.nan) for d in draws[m]])
            row[m] = {"value": round(full[m].get(k, np.nan), 1),
                      "ci95": [round(float(np.nanpercentile(v, 2.5)), 1), round(float(np.nanpercentile(v, 97.5)), 1)]}
        if len(labels) == 2:
            d = np.array([x.get(k, np.nan) - y.get(k, np.nan) for x, y in zip(draws[labels[0]], draws[labels[1]])])
            row["difference"] = {"value": round(full[labels[0]].get(k, np.nan) - full[labels[1]].get(k, np.nan), 1),
                                 "ci95": [round(float(np.nanpercentile(d, 2.5)), 1), round(float(np.nanpercentile(d, 97.5)), 1)],
                                 "share_A_better": round(float(np.nanmean(d > 0)), 3), "valid_resamples": int(np.sum(~np.isnan(d)))}
        out["results"][k] = row
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
