"""R3.M5b: parameters, GFLOPs and inference time of each trained detector at 640x640, batch 1, fp32.
Usage: python bench_eff.py {yolov5|yolov8|rfdetr} <weights> <tag>   (run each in its own environment)
Forward pass only (no NMS / box decoding), random input; CPU limited to 4 threads to mimic a modest PC.
Appends one JSON line to results/revision/efficiency.jsonl."""
import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
import json, os, platform, subprocess, sys, time, statistics as st
from pathlib import Path
import torch

kind, w, tag = sys.argv[1], sys.argv[2], sys.argv[3]
OUT = Path(_os.path.join(_M5_ROOT, r"results\revision\efficiency.jsonl"))


def load():
    if kind == "yolov5":
        sys.path.insert(0, os.environ["M5_CODAMAL_DIR"])
        import __main__
        try:
            import train_contrastive
            __main__.ProjectionHead = train_contrastive.ProjectionHead
        except Exception:
            pass
        m = torch.load(w, map_location="cpu", weights_only=False)
        m = (m.get("ema") or m["model"]).float()
        return m.fuse() if hasattr(m, "fuse") else m
    if kind == "yolov8":
        from ultralytics import YOLO
        return YOLO(w).model.float().fuse()
    if kind == "rfdetr":
        import rfdetr
        return rfdetr.RFDETRSmall(pretrain_weights=w, num_classes=4, resolution=640).model.model.float()
    raise SystemExit("unknown kind " + kind)


def flops(m, x):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            m(x)
        return fc.get_total_flops() / 1e9, "torch.utils.flop_counter"
    except Exception as e:
        return None, f"unavailable ({type(e).__name__}: {e})"


def timeit(m, x, warm, n, cuda):
    with torch.inference_mode():
        for _ in range(warm):
            m(x)
        ts = []
        for _ in range(n):
            if cuda:
                torch.cuda.synchronize()
            t = time.perf_counter(); m(x)
            if cuda:
                torch.cuda.synchronize()
            ts.append(1000 * (time.perf_counter() - t))
    return round(st.median(ts), 1)


m = load().eval()
x = torch.randn(1, 3, 640, 640)
n_par = sum(p.numel() for p in m.parameters())
if len(sys.argv) > 4 and sys.argv[4] == "--flops-only":
    # FLOPs must be counted outside inference_mode (inference tensors bypass the counter); try no_grad, then grad on
    res = {}
    with torch.no_grad():
        res["no_grad"] = flops(m, x)
    res["grad"] = flops(m, x)
    row = {"tag": tag, "params_M": round(n_par / 1e6, 2), **{k: (None if v[0] is None else round(v[0], 1), v[1]) for k, v in res.items()}}
    print(json.dumps(row), flush=True)
    with OUT.with_name("efficiency_flops.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    sys.exit(0)
gf, how = flops(m, x)
torch.set_num_threads(4)
cpu_ms = timeit(m, x, 3, 20, False)
gpu_ms, gpu = None, None
if torch.cuda.is_available():
    gpu = torch.cuda.get_device_name(0); mg, xg = m.cuda(), x.cuda()
    gpu_ms = timeit(mg, xg, 20, 100, True)
cpu = subprocess.run("wmic cpu get name", capture_output=True, text=True, shell=True).stdout.split("\n")[1].strip()
row = {"tag": tag, "kind": kind, "weights": w, "params_M": round(n_par / 1e6, 2), "GFLOPs": None if gf is None else round(gf, 1),
       "flops_tool": how, "cpu_ms_4threads": cpu_ms, "gpu_ms": gpu_ms, "cpu": cpu, "gpu": gpu,
       "torch": torch.__version__, "python": platform.python_version()}
print(json.dumps(row), flush=True)
with OUT.open("a") as f:
    f.write(json.dumps(row) + "\n")
