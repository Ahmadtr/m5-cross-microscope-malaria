"""Pre-flight checks for the revision training queues (CPU only, no training)."""
import os, sys, yaml, json, traceback
from pathlib import Path
S = Path(r"D:\Ahmad Tarawneh\M5_Malaria_DG"); C = S / "codamal" / "CodaMal"
ok = lambda m: print("OK  ", m); bad = lambda m: print("FAIL", m)
def check_yaml(p):
    d = yaml.safe_load(open(p)); root = Path(d["path"])
    for k in ("train", "val"):
        for sub in (d[k] if isinstance(d[k], list) else [d[k]]):
            q = root / sub; n = len(list(q.glob("*.png")) + list(q.glob("*.jpg"))) if q.exists() else -1
            (ok if n > 0 else bad)(f"{p.name}: {k} {sub} -> {n} images")
for y in ["m5_1000x_ours.yaml", "m5_fair.yaml", "m5_xfer_fair.yaml", "m5_oracle_fair.yaml", "m5_400x_fair.yaml", "m5_400x_xfer_fair.yaml",
          "m5_400x_test.yaml", "bbbc_r_fair.yaml", "bbbc_r_samtest.yaml", "bbbc_test.yaml"]:
    check_yaml(C / "data" / y)
R = S / "repo_test_data" / "codamal" / "yaml"
for y in ["m5_fair.yaml", "m5_1000x_ours.yaml", "bbbc_r_fair.yaml", "bbbc_r_samtest.yaml", "bbbc_test.yaml"]:
    check_yaml(R / y)
for n in ("HCM_1000x", "BBBC_r"):
    d = yaml.safe_load(open(S / "data" / "yolo" / n / "data.yaml")); print("    ", n, "data.yaml:", {k: d[k] for k in ("path", "train", "val")})
for n in ("coco/HCM_1000x", "coco/HCM_400x", "coco/BBBC_r"):
    for sp in ("train", "valid", "test"):
        f = S / "data" / n / sp / "_annotations.coco.json"
        (ok if f.exists() else bad)(f"{n}/{sp} json")
for f in ["code/m5_train.py", "code/m5_eval_v5.py", "code/m5_v8s_bbbc.py", "code/m5_v8s_rev.py", "codamal/CodaMal/m5_v5aug_gen.py",
          "codamal/CodaMal/m5_v5_final.py", "codamal/CodaMal/yolov5m.pt", "code/yolov8s.pt"]:
    (ok if (S / f).exists() else bad)(f)
