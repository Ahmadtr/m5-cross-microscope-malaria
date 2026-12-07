"""Fast version of m5mal.eval.codamal_epochs: score every epoch checkpoint on HCM VALIDATION only (45 images) and take
each epoch's LOW-COST TEST score from the run's own results.csv (for *_ep_* runs YOLOv5's training 'val' set is the LCM
test set). check_epoch_align.py showed the two test numbers agree to <= 0.11 mAP points over 47 epochs.

    python epochs_valonly.py RUN_DIR [RUN_DIR ...] [--max-epochs N]

Resumable: rows are appended to RUN/per_epoch_valonly.csv as they are computed; finished epochs are skipped.
For codamal_ep_s0_bs16 the val scores already computed by codamal_epochs (logged in rev_train1.log) are reused.
Selection rules reported per run: (a) epoch with best TEST fitness (CodaMal's released setup), (b) best HCM-VAL fitness
(test-independent), (c) last epoch. Fitness = YOLOv5's best.pt rule 0.1*mAP50 + 0.9*mAP50-95.
"""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import argparse, ast, csv, json, re, sys
from pathlib import Path
sys.path.insert(0, _REPO)
from m5mal.paths import CODAMAL_YAML, use_codamal

R = Path(_M5_ROOT)
COLS = ["epoch", "val_P", "val_R", "val_mAP50", "val_mAP50_95", "val_fit", "test_P", "test_R", "test_mAP50", "test_mAP50_95", "test_fit", "val_source"]
fit = lambda m50, m95: 0.1 * m50 + 0.9 * m95


def logged_test(run):
    with open(run / "results.csv") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    return {int(float(r["epoch"])): [float(r["metrics/precision"]), float(r["metrics/recall"]),
                                     float(r["metrics/mAP_0.5"]), float(r["metrics/mAP_0.5:0.95"])] for r in rows}


def logged_val_s0():
    out = {}
    for line in (R / "logs" / "rev_train1.log").read_text(errors="ignore").splitlines():
        m = re.search(r"\{'epoch': .*\}", line)
        if m:
            d = ast.literal_eval(m.group(0))
            out[d["epoch"]] = [d["val_P"], d["val_R"], d["val_mAP50"], d["val_mAP50_95"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--max-epochs", type=int)
    a = ap.parse_args()
    use_codamal()
    from m5mal.eval.codamal_val import _allow_contrastive_checkpoints
    _allow_contrastive_checkpoints()
    from utils import val as V
    summary = {}
    for run in a.runs:
        test = logged_test(run)
        reuse = logged_val_s0() if run.name == "codamal_ep_s0_bs16" else {}
        out = run / "per_epoch_valonly.csv"
        done = {}
        if out.exists():
            with open(out) as f:
                done = {int(r["epoch"]): r for r in csv.DictReader(f)}
        ckpts = sorted((run / "weights").glob("epoch*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
        if a.max_epochs:
            ckpts = ckpts[: a.max_epochs]
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            if new:
                w.writeheader()
            for p in ckpts:
                e = int(re.findall(r"\d+", p.stem)[0])
                if e in done:
                    continue
                if e in reuse:
                    v, src = reuse[e], "log"
                else:
                    r, _, _ = V.run(data=str(CODAMAL_YAML / "m5_fair.yaml"), weights=str(p), batch_size=32, imgsz=640, half=True,
                                    plots=False, verbose=False, project=str(run / "epoch_eval"), name="val", exist_ok=True)
                    v, src = list(r[:4]), "computed"
                t = test[e]
                row = dict(zip(COLS, [e, *v, fit(v[2], v[3]), *t, fit(t[2], t[3]), src]))
                w.writerow(row); f.flush(); done[e] = row
                print(run.name, "epoch", e, "HCMval mAP50 %.1f" % (100 * v[2]), "| LCMtest mAP50 %.1f" % (100 * t[2]), src, flush=True)
        rows = [{k: (float(x) if k != "val_source" else x) for k, x in r.items()} for r in done.values()]
        rows.sort(key=lambda r: r["epoch"])
        a_ = max(rows, key=lambda r: r["test_fit"]); b_ = max(rows, key=lambda r: r["val_fit"]); c_ = rows[-1]
        summary[run.name] = {"n_epochs": len(rows), "test_selected": [int(a_["epoch"]), round(100 * a_["test_mAP50"], 1)],
                             "val_selected": [int(b_["epoch"]), round(100 * b_["test_mAP50"], 1)], "last": [int(c_["epoch"]), round(100 * c_["test_mAP50"], 1)]}
        print("SUMMARY", run.name, summary[run.name], flush=True)
    (R / "results" / "revision" / "epoch_selection.json").write_text(json.dumps(summary, indent=1)) if not a.max_epochs else None


if __name__ == "__main__":
    main()
