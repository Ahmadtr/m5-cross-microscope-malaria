"""Print Python and key package versions of the current environment (for the paper's reproducibility note, R2.10)."""
import importlib.metadata as m, platform
have = {d.metadata["Name"].lower(): d.version for d in m.distributions()}
print(platform.python_version(), {p: have.get(p) for p in ["rfdetr", "ultralytics", "torch", "torchvision", "numpy", "opencv-python", "supervision"]})
