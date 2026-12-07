"""Operating-point analyses on saved predictions (CPU only, no training). Every operating threshold is fixed on SOURCE
VALIDATION data (R2.9): BBBC041 -> its validation split (the checkpoint-selection split); M5 -> HCM validation images.
  A. BBBC041 (80/10/10 models, 5 seeds each): max-F1 confidence on validation, held-out and official test (operating-
     point shift, R3.m6b), and recall / false detections per image on held-out and official test at the validation
     threshold.
  B. M5 LCM test at 1000x (R3.M11a): at the HCM-validation threshold, object recall, false detections per field,
     share of fields with at least one detection (image-level sensitivity; every LCM test field contains parasites,
     so specificity cannot be estimated), agreement of predicted and true parasite counts per field.
  C. (R3.m9) pairs of boxes of different stages on the same cell (IoU >= 0.5), at the threshold and over all outputs.
Recall and false detections use the metric's matching (same stage, IoU >= 0.5, one-to-one).
Writes results/revision/operating_point.json."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import glob, json, sys, statistics as st
from pathlib import Path
import numpy as np, torch, torchvision
sys.path.insert(0, _REPO)
from m5mal.data.yolo_io import load_split
from m5mal.eval.score import PROTOCOLS, load_predictions
from m5mal.paths import yolo_dataset
from m5mal.viz.common import best_f1_threshold, detections, match

R = _os.path.join(_M5_ROOT, r"results")
OUT = Path(R + r"\revision\operating_point.json")
_GT = {}


def gt(proto, key):
    if (proto, key) not in _GT:
        ds, split, _ = PROTOCOLS[proto][key]
        _GT[(proto, key)] = load_split(yolo_dataset(ds), split)
    return _GT[(proto, key)]


def runs(pat):
    return sorted(p for p in glob.glob(pat) if Path(p).is_dir())


def rank(a):
    a = np.asarray(a, float); o = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); r[o] = np.arange(len(a))
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def spearman(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def cross_dups(d, iou_thr=0.5):
    """Pairs of detections on one image with different stages and IoU >= iou_thr (i.e. the same cell)."""
    if len(d) < 2:
        return 0
    b = torch.as_tensor(np.asarray(d[:, :4], dtype=np.float64))
    iou = torchvision.ops.box_iou(b, b).numpy()
    diff = d[:, 5][:, None] != d[:, 5][None, :]
    return int(np.triu((iou >= iou_thr) & diff, 1).sum())


def at_threshold(dets, g, thr):
    """Object recall, false detections per image, detections kept, per-image predicted counts, cross-stage pairs."""
    tp = fp = fn = dup = 0; n_pred = {}
    for k, gg in g.items():
        d = dets[k][dets[k][:, 4] >= thr]
        a, b, c = match(d, gg)
        tp, fp, fn = tp + len(a), fp + len(b), fn + len(c)
        n_pred[k] = len(d); dup += cross_dups(d)
    return {"recall": tp / max(tp + fn, 1), "fp_per_image": fp / len(g), "dets": tp + fp, "dups": dup,
            "dups_per100": 100 * dup / max(tp + fp, 1)}, n_pred


def summ(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"n": len(vals), "mean": round(st.mean(vals), 3), "sd": round(st.stdev(vals), 3) if len(vals) > 1 else None,
            "min": round(min(vals), 3), "max": round(max(vals), 3), "values": [round(v, 3) for v in vals]}


def summarise(rows):
    fields = sorted({f for r in rows for f, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    return {f: summ([r.get(f) for r in rows]) for f in fields}


out = {"facts": {}, "bbbc": {}, "m5": {}}
gL = gt("m5_1000x", "LCM")
cnt = [len(v) for v in gL.values()]
out["facts"] = {"lcm_test_images": len(cnt), "images_without_parasite": sum(c == 0 for c in cnt),
                "parasites": int(sum(cnt)), "median_per_image": float(np.median(cnt)), "max_per_image": int(max(cnt)),
                "hcm_val_images": len(gt("m5_1000x_hcmval", "HCMVAL"))}
print("FACTS", out["facts"], flush=True)

# ---- A. BBBC041 (80/10/10 split): VAL = checkpoint-selection split, SAMTEST = held-out, LCM = official test
BB = {"rf": R + r"\revision\bbbc_r\rf_small_bbbc_r_v5aug_640_s*", "v5m": R + r"\codamal_repro\bbbcr_v5m_s*",
      "v8s": R + r"\yolov8s_bbbc_r_default_640_s*"}
for m, pat in BB.items():
    rows = []
    for r in runs(pat):
        p = load_predictions(Path(r))
        dv = {key: detections(p[key], gt("bbbc_r", key)) for key in ("VAL", "SAMTEST", "LCM")}
        row = {"run": Path(r).name}
        for key in ("VAL", "SAMTEST", "LCM"):
            row[f"f1thr_{key}"] = best_f1_threshold(dv[key], gt("bbbc_r", key))
        thr = row["f1thr_VAL"]
        for key in ("SAMTEST", "LCM"):
            res, _ = at_threshold(dv[key], gt("bbbc_r", key), thr)
            row.update({f"{a}_{key}": b for a, b in res.items()})
        rows.append(row)
        print(f"BBBC {m:4s}", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in row.items()}, flush=True)
    out["bbbc"][m] = {"runs": rows, **summarise(rows)}


# ---- B/C. M5 LCM test (1000x) at the HCM-validation threshold
gV = gt("m5_1000x_hcmval", "HCMVAL")
keys = sorted(gL); truth = np.array([len(gL[k]) for k in keys])
M5 = {"rf_xfer": (R + r"\rf_small_1000x_v5augxfer_640_s*", R + r"\revision\hcmval"),
      "rf_nolcm": (R + r"\rf_small_1000x_v5aug_640_s*", R + r"\revision\hcmval"),
      "codamal": (R + r"\revision\selpreds\codamal_s*", R + r"\revision\selpreds_hcmval"),
      "v5m": (R + r"\revision\selpreds\v5m_s?", R + r"\revision\selpreds_hcmval"),
      "v5m_xfer": (R + r"\revision\selpreds\v5m_xfer_s*", R + r"\revision\selpreds_hcmval")}
for m, (pat, vdir) in M5.items():
    rows = []
    for r in runs(pat):
        name = Path(r).name
        pv_dir = Path(vdir) / name
        if not (pv_dir / "predictions.json").exists():
            print("!! no HCM-validation predictions for", name, flush=True); continue
        pv = load_predictions(pv_dir)["HCMVAL"]
        thr = best_f1_threshold(detections(pv, gV), gV)
        dl = detections(load_predictions(Path(r))["LCM"], gL)
        res, n_pred = at_threshold(dl, gL, thr)
        npred = np.array([n_pred[k] for k in keys])
        row = {"run": name, "thr_hcmval": thr, **res,
               "image_sens": float((npred > 0).mean()), "rho": spearman(npred, truth),
               "count_mae": float(np.abs(npred - truth).mean()), "count_ratio": float(npred.sum() / truth.sum()),
               "dups_all_per100": 100 * sum(cross_dups(dl[k]) for k in keys) / max(sum(len(dl[k]) for k in keys), 1)}
        rows.append(row)
        print(f"M5 {m:9s}", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in row.items()}, flush=True)
    out["m5"][m] = {"runs": rows, **summarise(rows)}

OUT.write_text(json.dumps(out, indent=1))
print("WROTE", OUT)
