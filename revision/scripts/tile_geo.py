"""List the image sizes of the M5 1000x LCM test set and the tile overlaps (original pixels) at factors 1.39 and 1.6."""
import sys, collections
sys.path.insert(0, r"D:\Ahmad Tarawneh\M5_Malaria_DG\repo_test")
from m5mal.paths import yolo_dataset
from PIL import Image
root = yolo_dataset("LCM_1000x"); c = collections.Counter(); mx = 0
for lab in sorted((root / "labels" / "test").glob("*.txt")):
    img = next((root / "images" / "test").glob(lab.stem + ".*")); w, h = Image.open(img).size; c[(w, h)] += 1
    for r in lab.read_text().split("\n"):
        q = r.split()
        if len(q) == 5:
            mx = max(mx, float(q[3]) * w, float(q[4]) * h)
print("images", sum(c.values()), "distinct sizes", len(c), "largest box side", round(mx, 1))
for (w, h), k in sorted(c.items()):
    print(w, h, k, [(s, 2 * round(w / s) - w, 2 * round(h / s) - h) for s in (1.39, 1.6)])
