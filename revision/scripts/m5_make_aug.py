import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
# Build HCM_1000x_lcmaug: original HCM train + 1 "low-cost-microscope-style" copy per image (photometric only, labels unchanged).
# Params set from measured HCM->LCM gap: blur (~40% less sharp), contrast x0.7-0.9, warm/pink white balance, R/B channel shift, mild noise.
import cv2, numpy as np, json, os, shutil, random, sys, zlib
from pathlib import Path
from multiprocessing import Pool
cv2.setNumThreads(1)
TAG = sys.argv[1] if len(sys.argv) > 1 else '_lcmaug'; SLO, SHI = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (1.5, 4.0)
D = Path(_os.path.join(_M5_ROOT, r'data')); SRC, DST = D / 'yolo' / 'HCM_1000x', D / 'yolo' / f'HCM_1000x{TAG}'
CS, CD = D / 'coco' / 'HCM_1000x', D / 'coco' / f'HCM_1000x{TAG}'


def lcm_style(img, seed):
    r = np.random.default_rng(seed); im = img.astype(np.float32)
    s = r.uniform(SLO, SHI); im = cv2.GaussianBlur(im, (0, 0), s)                                  # defocus / soft lens
    gains = np.array([r.normal(0.93, 0.04), r.normal(1.085, 0.04), r.normal(1.06, 0.04)])         # BGR: less blue, more green/red
    im = im * gains
    c = r.uniform(0.7, 0.9); m = im.mean((0, 1), keepdims=True); im = m + c * (im - m)            # lower contrast
    for ch in (0, 2):                                                                              # chromatic fringes
        dx, dy = r.integers(-4, 5, 2); im[..., ch] = np.roll(im[..., ch], (int(dy), int(dx)), (0, 1))
    im += r.normal(0, 2.0, im.shape).astype(np.float32)
    return np.clip(im, 0, 255).astype(np.uint8)


def work(p):
    out = DST / 'images' / 'train' / f'{p.stem}_lcm{p.suffix}'
    if not out.exists(): cv2.imwrite(str(out), lcm_style(cv2.imread(str(p)), zlib.crc32(p.stem.encode())), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return p.name


def link(a, b):
    if not b.exists(): os.link(a, b)


if __name__ == '__main__':
    print('free disk D: GB', round(shutil.disk_usage(_M5_ROOT).free / 1e9, 1), flush=True)
    for sp in ('train', 'val', 'test'):
        for k in ('images', 'labels'):
            (DST / k / sp).mkdir(parents=True, exist_ok=True)
            for f in (SRC / k / sp).iterdir(): link(f, DST / k / sp / f.name)
    tr = sorted((SRC / 'images' / 'train').iterdir())
    for p in tr:
        lab = SRC / 'labels' / 'train' / f'{p.stem}.txt'
        if lab.exists(): shutil.copyfile(lab, DST / 'labels' / 'train' / f'{p.stem}_lcm.txt')
    with Pool(6) as pool:
        for i, _ in enumerate(pool.imap_unordered(work, tr)):
            if i % 100 == 0: print('aug', i, '/', len(tr), flush=True)
    (DST / 'data.yaml').write_text((SRC / 'data.yaml').read_text().replace('HCM_1000x', f'HCM_1000x{TAG}'))
    # COCO copy: valid/test linked; train = original + _lcm duplicates
    for sp in ('valid', 'test', 'train'):
        (CD / sp).mkdir(parents=True, exist_ok=True)
        for f in (CS / sp).iterdir():
            if f.suffix != '.json': link(f, CD / sp / f.name)
        js = json.load(open(CS / sp / '_annotations.coco.json'))
        if sp == 'train':
            mi, ma = max(i['id'] for i in js['images']) + 1, max(a['id'] for a in js['annotations']) + 1
            idmap, new_im, new_an = {}, [], []
            for im in js['images']:
                st, ext = os.path.splitext(im['file_name']); n = dict(im, id=im['id'] + mi, file_name=f'{st}_lcm{ext}'); idmap[im['id']] = n['id']; new_im.append(n)
                link(DST / 'images' / 'train' / n['file_name'], CD / 'train' / n['file_name'])
            for a in js['annotations']: new_an.append(dict(a, id=a['id'] + ma, image_id=idmap[a['image_id']]))
            js['images'] += new_im; js['annotations'] += new_an
        json.dump(js, open(CD / sp / '_annotations.coco.json', 'w'))
        print('coco', sp, len(js['images']), 'images', len(js['annotations']), 'boxes', flush=True)
    print('yolo train images:', len(list((DST / 'images' / 'train').iterdir())), 'labels:', len(list((DST / 'labels' / 'train').iterdir())))
    print('BUILD DONE', flush=True)
