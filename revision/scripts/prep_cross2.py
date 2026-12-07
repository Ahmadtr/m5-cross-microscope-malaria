"""Server-side preparation for rev_cross2.bat: (1) add the 'bbbc_r' target to the two cross-dataset modules of this repository,
(2) check that every weight file named in rev_cross2.bat exists. Prints what it changed; changes nothing else."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import re
from pathlib import Path
R = Path(_M5_ROOT)
for f in (Path(_REPO) / "m5mal" / "eval" / "cross_dataset.py", Path(_REPO) / "m5mal" / "eval" / "cross_yolov5.py"):
    s = f.read_text(encoding="utf-8")
    old = 'TARGETS = {"bbbc": "bbbc", "m5": "m5_1000x"}'
    if '"bbbc_r": "bbbc_r"' in s:
        print("already patched", f.name)
    else:
        assert s.count(old) == 1, f.name
        f.write_text(s.replace(old, 'TARGETS = {"bbbc": "bbbc", "m5": "m5_1000x", "bbbc_r": "bbbc_r"}'), encoding="utf-8")
        print("patched", f.name)
bat = (R / "logs" / "rev_cross2.bat").read_text()
ws = sorted(set(re.findall(r'--weights "([^"]+)"', bat)))
missing = [w for w in ws if not Path(w).exists()]
print(len(ws), "weight files referenced;", len(missing), "missing")
for w in missing:
    print("MISSING", w)
