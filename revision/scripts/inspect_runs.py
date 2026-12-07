"""Inspect revision runs as they finish: score every new prediction file and flag anything outside the expected range.
python inspect_runs.py  -> table of all revision runs; '!!' marks a missing file, a crash, or a score outside its range."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import csv, json, re, sys
from pathlib import Path
sys.path.insert(0, _REPO)
from m5mal.eval.score import score_run
R = Path(_os.path.join(_M5_ROOT, r"results")); CR = R / "codamal_repro"
# (run folder, protocol, key, expected range of mAP50) -- ranges from the existing seeds of the same configuration, widened
RF = [(f"rf_small_1000x_v5augxfer_640_s{s}", "m5_1000x", "LCM", (60, 72)) for s in (3, 4)] + \
     [(f"rf_small_1000x_640_s{s}", "m5_1000x", "LCM", (38, 52)) for s in (1, 2)] + \
     [(f"rf_small_1000x_v5auglcm_640_s{s}", "m5_1000x", "LCM", (55, 80)) for s in (42, 1, 2, 3, 4)] + \
     [(f"rf_small_400x_v5augxfer_640_s{s}", "m5_400x", "LCM", (45, 75)) for s in (42, 1, 2, 3, 4)] + \
     [(f"rf_small_400x_v5aug_640_s{s}", "m5_400x", "LCM", (44, 54)) for s in (3, 4)] + \
     [(f"yolov8s_bbbc_640_s{s}", "bbbc", "LCM", (15, 32)) for s in (3, 4)] + \
     [(f"yolov8s_m5_{a}_640_s{s}", "m5_1000x", "LCM", (20, 60)) for a in ("default", "v5aug") for s in range(5)] + \
     [(f"revision/bbbc_r/rf_small_bbbc_r_v5aug_640_s{s}", "bbbc_r", "SAMTEST", (60, 80)) for s in (42, 1, 2, 3, 4)] + \
     [(f"yolov8s_bbbc_r_default_640_s{s}", "bbbc_r", "SAMTEST", (60, 80)) for s in range(5)]
V5 = [f"codamal_ep_s{s}_bs16" for s in range(5)] + [f"base_ep_s{s}" for s in (1, 2, 3, 4)] + [f"xfer_s{s}" for s in (3, 4)] + \
     ["codamal_s0_bs32_retry"] + [f"oracle_s{s}" for s in range(5)] + [f"xfer400_s{s}" for s in range(5)] + \
     [f"base400_fair_s{s}" for s in (3, 4)] + [f"codamal400_s{s}_bs16" for s in range(5)] + [f"bbbcr_v5m_s{s}" for s in range(5)]
print(f"{'run':52s} {'status':9s} score")
for name, proto, key, (lo, hi) in RF:
    d = R / name
    if not d.exists(): continue
    try:
        res = score_run(d, proto); v = res[key]["mAP50"]
        extra = "  ".join(f"{k} {r['mAP50']:.1f}" for k, r in res.items() if k != key)
        flag = "" if lo <= v <= hi else f"  !! outside expected {lo}-{hi}"
        print(f"{name:52s} {'done':9s} {key} {v:5.1f}  {extra}{flag}")
    except FileNotFoundError:
        print(f"{name:52s} {'running':9s}")
    except Exception as e:
        print(f"{name:52s} !! ERROR {type(e).__name__}: {e}")
for name in V5:
    d = CR / name; f = d / "results.csv"
    if not f.exists(): continue
    rows = [[c.strip() for c in r] for r in csv.reader(open(f))]; hdr, rows = rows[0], rows[1:]
    i50 = next(i for i, h in enumerate(hdr) if "mAP_0.5" in h and "0.95" not in h)
    m = [float(r[i50]) for r in rows]
    nan = any(x != x for x in m)
    done = (d / "weights" / "last.pt").exists() and len(rows) >= 60
    ep = len(list((d / "weights").glob("epoch*.pt")))
    print(f"{name:52s} {'done' if done else 'running':9s} epochs {len(rows):2d}  val mAP50 last {100*m[-1]:5.1f}  best {100*max(m):5.1f}"
          + (f"  saved epochs {ep}" if "_ep_" in name else "") + ("  !! NaN" if nan else ""))
