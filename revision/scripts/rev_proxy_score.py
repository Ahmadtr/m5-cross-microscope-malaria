"""Test-independent selection proxy: score RF-DETR configurations on LOW-COST TRAINING images whose labels were
transferred from the paired HCM images (yolo/LCM_1000x_xfer/train; no LCM annotation is used for selection).

    python rev_proxy_score.py            -> table + results/revision/proxy_scores.json

For each run under results/revision/proxy/<run>/predictions.json (key PROXY) it reports
  XFER : mAP50 against the transferred labels           (the selection score)
  OFF  : mAP50 against the official LCM training labels  (same images; only to check that the proxy labels are adequate)
plus ring+trophozoite mAP. 'clean' = the configuration never saw low-cost training images during training
(HCM-only, including the LCM-style augmentation lcmaug2); 'saw-LCM' runs (self-training st05, which trained on
unlabelled LCM training images) are listed but are not valid candidates for this proxy.
"""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, _REPO)
from m5mal.data.yolo_io import load_split
from m5mal.eval.metric import evaluate
from m5mal.eval.score import load_predictions

R = Path(_M5_ROOT)
P = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "results" / "revision" / "proxy"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "results" / "revision" / "proxy_scores.json"
gx = load_split(R / "data" / "yolo" / "LCM_1000x_xfer", "train")
go_all = load_split(R / "data" / "yolo" / "LCM_1000x", "train")
go = {k: go_all[k] for k in gx}
assert len(gx) == len(go) and all(k in go_all for k in gx), "stem mismatch between transferred and official labels"
print(f"proxy images {len(gx)}; boxes transferred {sum(len(v) for v in gx.values())}, official {sum(len(v) for v in go.values())}")

def rt(r):
    pc = r["per_class"]; v = [pc[c] for c in ("ring", "trophozoite") if c in pc]
    return round(float(np.mean(v)), 1)

def config(name):
    return re.sub(r"_s\d+$", "", name)

out, by_cfg = {}, defaultdict(list)
for d in sorted(p for p in P.iterdir() if (p / "predictions.json").exists()):
    pr = load_predictions(d)["PROXY"]
    miss = [k for k in gx if k not in pr]
    x, o = evaluate(pr, gx), evaluate(pr, go)
    tag = "saw-LCM" if "st05" in d.name else "clean"  # lcmaug: HCM images only (see Table 6 footnote)
    out[d.name] = {"xfer": x, "off": o, "xfer_rt": rt(x), "off_rt": rt(o), "tag": tag, "n_pred_images": len(pr), "missing": len(miss)}
    by_cfg[config(d.name)].append(out[d.name])
    print(f"{d.name:36s} {tag:8s} XFER {x['mAP50']:5.1f} (r+t {rt(x):5.1f})  OFF {o['mAP50']:5.1f} (r+t {rt(o):5.1f})  "
          f"{x['per_class']}{'  !! missing ' + str(len(miss)) if miss else ''}")
print("\nper configuration (mean over seeds):")
summ = {}
for c, rs in sorted(by_cfg.items(), key=lambda kv: -np.mean([r["xfer"]["mAP50"] for r in kv[1]])):
    summ[c] = {k: round(float(np.mean(v)), 1) for k, v in {
        "xfer": [r["xfer"]["mAP50"] for r in rs], "off": [r["off"]["mAP50"] for r in rs],
        "xfer_rt": [r["xfer_rt"] for r in rs], "off_rt": [r["off_rt"] for r in rs]}.items()} | {"n": len(rs), "tag": rs[0]["tag"]}
    s = summ[c]; print(f"  {c:32s} {s['tag']:8s} n={s['n']}  XFER {s['xfer']:5.1f}  OFF {s['off']:5.1f}  r+t XFER {s['xfer_rt']:5.1f}")
clean = {c: s for c, s in summ.items() if s["tag"] == "clean"}
if clean:
    print("\nproxy pick among clean configurations (4-stage):", max(clean, key=lambda c: clean[c]["xfer"]),
          "| ring+troph:", max(clean, key=lambda c: clean[c]["xfer_rt"]))
OUT.write_text(json.dumps({"runs": out, "configs": summ}, indent=1))
