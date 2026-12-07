"""Read-only check: are the per-epoch TEST scores that codamal_epochs recomputes identical to the ones YOLOv5 already
logged during training (results.csv; for *_ep_* runs the training 'val' set IS the LCM test set)?
If yes, the slow per-epoch test re-evaluation can be skipped and only HCM val needs scoring per epoch."""
import ast, csv, re
from pathlib import Path
R = Path(r"D:\Ahmad Tarawneh\M5_Malaria_DG")
rows = [ast.literal_eval(m.group(0)) for line in (R / "logs" / "rev_train1.log").read_text(errors="ignore").splitlines()
        if (m := re.search(r"\{'epoch': .*\}", line))]
print("per-epoch rows found in log:", len(rows))
with open(R / "results" / "codamal_repro" / "codamal_ep_s0_bs16" / "results.csv") as f:
    rc = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
print("results.csv rows:", len(rc), "columns:", [k for k in rc[0] if "metrics" in k])
diffs = []
for r in rows:
    e = r["epoch"]; t = rc[e]
    assert int(float(t["epoch"])) == e, ("epoch index mismatch", e, t["epoch"])
    d50 = abs(100 * r["test_mAP50"] - 100 * float(t["metrics/mAP_0.5"]))
    d95 = abs(100 * r["test_mAP50_95"] - 100 * float(t["metrics/mAP_0.5:0.95"]))
    diffs.append((e, round(100 * r["test_mAP50"], 2), round(100 * float(t["metrics/mAP_0.5"]), 2), round(d50, 2), round(d95, 2)))
for x in diffs[:5] + diffs[-3:]:
    print("epoch %2d  recomputed %.2f  logged %.2f  |diff50| %.2f  |diff50-95| %.2f" % x)
print("max |diff| mAP50 %.2f, mAP50-95 %.2f over %d epochs" % (max(d[3] for d in diffs), max(d[4] for d in diffs), len(diffs)))
print("HCM val mAP50 per epoch so far:", [round(100 * r["val_mAP50"], 1) for r in rows])
