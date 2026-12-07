"""CodaMal paired loader at 400x with fix 4 (CPU): build the dataset and draw items, incl. unpaired/empty-pair fields."""
import sys, os, yaml
from pathlib import Path
C = Path(r"D:\Ahmad Tarawneh\M5_Malaria_DG\codamal\CodaMal"); sys.path.insert(0, str(C)); os.chdir(C)
from utils.dataloaders_contrastive import LoadImagesAndLabels
hyp = yaml.safe_load(open(C / "config.yaml"))
P = r"D:\Ahmad Tarawneh\M5_Malaria_DG\data\codamal\Images\HCM\train\400x"
ds = LoadImagesAndLabels(P, img_size=640, batch_size=16, augment=True, hyp=hyp, stride=32, prefix="check: ")
same = sum(h == l for h, l in zip(ds.im_files, ds.im_files_lcm)); print("HCM images", len(ds.im_files), "| own-pair fallback", same)
import random
idx = [i for i, (h, l) in enumerate(zip(ds.im_files, ds.im_files_lcm)) if h == l][:3] + [i for i, (h, l) in enumerate(zip(ds.im_files, ds.im_files_lcm)) if h != l][:3]
for i in idx:
    out = ds[i]; print("item", i, "ok, parts:", len(out), [getattr(o, "shape", type(o).__name__) for o in out][:6])
P1 = r"D:\Ahmad Tarawneh\M5_Malaria_DG\data\codamal\Images\HCM\train\1000x"
ds1 = LoadImagesAndLabels(P1, img_size=640, batch_size=16, augment=False, hyp=hyp, stride=32, prefix="check1000: ")
print("1000x fallback count (must be 0):", sum(h == l for h, l in zip(ds1.im_files, ds1.im_files_lcm)))
