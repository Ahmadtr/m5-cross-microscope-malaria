import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
# Plain self-training dataset (reference): HCM train (real labels) + LCM train images as UNPAIRED unlabelled data with teacher pseudo-labels (conf >= TH).
# Writes data\coco\HCM_1000x_st{TAG}\{train,valid,test}. valid/test = original HCM. LCM files get prefix 'LCM_' (same names as HCM).
import json, os, sys
from pathlib import Path
ROOT = Path(_M5_ROOT); D = ROOT / 'data'
TH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5; TAG = sys.argv[2] if len(sys.argv) > 2 else '_st05'
CS, CD = D / 'coco' / 'HCM_1000x', D / 'coco' / f'HCM_1000x{TAG}'; LI = D / 'yolo' / 'LCM_1000x' / 'images' / 'train'
pre = json.load(open(ROOT / 'results' / 'pseudo' / 'rf_base_LCMtrain.json'))
NAMES = ['ring', 'trophozoite', 'schizont', 'gametocyte']


def link(a, b):
    if not b.exists(): os.link(a, b)


if __name__ == '__main__':
    from PIL import Image
    for sp in ('valid', 'test', 'train'):
        (CD / sp).mkdir(parents=True, exist_ok=True)
        for f in (CS / sp).iterdir():
            if f.suffix != '.json': link(f, CD / sp / f.name)
        js = json.load(open(CS / sp / '_annotations.coco.json'))
        if sp == 'train':
            cid = {c['name']: c['id'] for c in js['categories']}; cmap = [cid[n] for n in NAMES]
            iid, aid = max(i['id'] for i in js['images']) + 1, max(a['id'] for a in js['annotations']) + 1; npl = [0, 0, 0, 0]
            for name in sorted(pre):
                W, H = Image.open(LI / name).size; fn = 'LCM_' + name; link(LI / name, CD / 'train' / fn)
                js['images'].append({'id': iid, 'file_name': fn, 'width': W, 'height': H})
                for x0, y0, x1, y1, s, c in pre[name]:
                    if s < TH: continue
                    js['annotations'].append({'id': aid, 'image_id': iid, 'category_id': cmap[int(c)], 'bbox': [x0, y0, x1 - x0, y1 - y0], 'area': (x1 - x0) * (y1 - y0), 'iscrowd': 0}); aid += 1; npl[int(c)] += 1
                iid += 1
            print('pseudo-labels added per stage:', dict(zip(NAMES, npl)))
        json.dump(js, open(CD / sp / '_annotations.coco.json', 'w'))
        print(sp, len(js['images']), 'images', len(js['annotations']), 'boxes', flush=True)
    print('ST BUILD DONE', flush=True)
