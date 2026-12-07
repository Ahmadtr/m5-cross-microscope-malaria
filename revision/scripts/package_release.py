"""Zip the saved detections of every run behind the paper's tables for the GitHub release bspc-r1.
Only prediction files and small run metadata are included (no weights, no images). Paths inside the zips are relative
to the results root, so unzipping all of them into one folder recreates the layout that revision/README.md refers to.
Each zip carries MANIFEST.csv (run, file, bytes, sha256)."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import glob, hashlib, io, sys, zipfile
from pathlib import Path

R = Path(_os.path.join(_M5_ROOT, r"results")); OUT = R / "revision" / "release"
FILES = ("predictions.json", "preds_test.json", "cross_dataset.json", "eval.json")
GROUPS = {
    "m5_1000x_table2": ["rf_small_1000x_v5aug_640_s*", "rf_small_1000x_v5augxfer_640_s*", "rf_small_1000x_v5auglcm_640_s*",
                        "revision/selpreds/v5m_s?", "revision/selpreds/v5m_xfer_s?", "revision/selpreds/codamal_s?",
                        "revision/selpreds/codamal_bs32_s0", "revision/selpreds/v5m_oracle_s*",
                        "yolov8s_m5_default_640_s*", "yolov8s_m5_v5aug_640_s*"],
    "m5_400x_table2": ["rf_small_400x_v5aug_640_s*", "rf_small_400x_v5augxfer_640_s*", "revision/selpreds/v5m_400_s*",
                       "revision/selpreds/v5m_xfer_400_s*", "revision/selpreds/codamal_400_s*"],
    "bbbc041_80_10_10_table3": ["revision/bbbc_r/rf_small_bbbc_r_v5aug_640_s*", "codamal_repro/bbbcr_v5m_s*",
                                "yolov8s_bbbc_r_default_640_s*"],
    "cross_dataset_table4": ["revision/cross/*/*", "revision/cross2/*/*"],
    "ablation_table6": ["rf_small_1000x_512_s42", "rf_small_1000x_640_s*", "rf_small_1000x_1280_s*",
                        "rf_small_1000x_lcmaug2_1280_s*", "rf_small_1000x_st05_1280_s42", "revision/hcmval/*",
                        "revision/proxy/*"],
    "hcm_validation_thresholds": ["revision/selpreds_hcmval/*"],
}
OUT.mkdir(parents=True, exist_ok=True)
only = set(sys.argv[1:])
for name, pats in GROUPS.items():
    if only and name not in only:
        continue
    runs = sorted({Path(p) for pat in pats for p in glob.glob(str(R / pat)) if Path(p).is_dir()})
    man, n = ["run,file,bytes,sha256"], 0
    with zipfile.ZipFile(OUT / f"{name}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for run in runs:
            for f in FILES:
                p = run / f
                if p.exists():
                    b = p.read_bytes(); arc = p.relative_to(R).as_posix()
                    z.writestr(arc, b); n += 1
                    man.append(f"{run.relative_to(R).as_posix()},{f},{len(b)},{hashlib.sha256(b).hexdigest()}")
        z.writestr("MANIFEST.csv", "\n".join(man) + "\n")
    print(f"{name}: {len(runs)} runs, {n} files, {(OUT / f'{name}.zip').stat().st_size / 1e6:.1f} MB", flush=True)
