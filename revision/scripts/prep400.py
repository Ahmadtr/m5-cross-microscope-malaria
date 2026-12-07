import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
# 400x layout for their loader + yamls (our project folder only)
import os, shutil
from pathlib import Path
P = Path(_M5_ROOT); R = P / 'codamal' / 'CodaMal'; Y = P / 'data' / 'yolo'; D = P / 'data' / 'codamal' / 'Images'
for mic, sp in [('HCM', 'train'), ('HCM', 'val'), ('LCM', 'test')]:
    o = D / mic / sp / '400x'; o.mkdir(parents=True, exist_ok=True); n = 0
    for im in (Y / f'{mic}_400x' / 'images' / sp).iterdir():
        if not (o / im.name).exists(): os.link(im, o / im.name)
        lb = Y / f'{mic}_400x' / 'labels' / sp / (im.stem + '.txt')
        if lb.exists(): shutil.copyfile(lb, o / (im.stem + '.txt')); n += 1
    print(mic, sp, '400x images', len([p for p in o.iterdir() if p.suffix != '.txt']), 'labels', n)
names = "names:\n  0: ring\n  1: trophozoite\n  2: schizont\n  3: gametocyte\n"; base = f"path: {D.as_posix()}\n"
(R / 'data' / 'm5_400x_fair.yaml').write_text(base + "train: HCM/train/400x\nval: HCM/val/400x\n" + names)
(R / 'data' / 'm5_400x_test.yaml').write_text(base + "train: HCM/train/400x\nval: LCM/test/400x\n" + names)
print('PREP400 DONE')
