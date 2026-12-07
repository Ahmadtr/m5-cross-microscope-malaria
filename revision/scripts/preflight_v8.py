import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
from ultralytics.cfg import get_cfg
import importlib.util, sys
spec = importlib.util.spec_from_file_location("v8", _os.path.join(_HERE, r"m5_v8s_rev.py")); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
c = get_cfg(overrides=dict(model="yolov8s.pt", data="x.yaml", imgsz=640, epochs=100, patience=30, batch=16, workers=4, seed=0, deterministic=True, plots=False, **m.V5AUG))
print("ultralytics accepts V5AUG:", {k: getattr(c, k) for k in m.V5AUG})
