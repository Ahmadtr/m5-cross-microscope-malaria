from ultralytics.cfg import get_cfg
import importlib.util, sys
spec = importlib.util.spec_from_file_location("v8", r"D:\Ahmad Tarawneh\M5_Malaria_DG\code\m5_v8s_rev.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
c = get_cfg(overrides=dict(model="yolov8s.pt", data="x.yaml", imgsz=640, epochs=100, patience=30, batch=16, workers=4, seed=0, deterministic=True, plots=False, **m.V5AUG))
print("ultralytics accepts V5AUG:", {k: getattr(c, k) for k in m.V5AUG})
