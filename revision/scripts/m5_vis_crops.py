import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
# Visibility audit crops: 150 random LCM-test ring labels + 30 unlabelled RBC controls, each shown as HCM twin | LCM.
# HCM twin located by registering the pair (LCM box mapped back with the inverse transform). Blinded: type/score go to key.csv only.
import cv2, numpy as np, json, random, csv
from pathlib import Path
from m5_xfer import register
from m5_rbc import find_rbc
ROOT = Path(_M5_ROOT); Y = ROOT / 'data' / 'yolo'; OUT = ROOT / 'results' / 'vis_review'; (OUT / 'crops').mkdir(parents=True, exist_ok=True)
PRED = json.load(open(ROOT / 'results' / 'rf_small_1000x_lcmaug2_1280_s42' / 'preds_test.json'))['LCM']
S = 220


def boxes(mic, stem, W, H):
    f = Y / f'{mic}_1000x' / 'labels' / 'test' / f'{stem}.txt'; out = []
    for l in (f.read_text().split('\n') if f.exists() else []):
        if l.strip(): c, cx, cy, w, h = map(float, l.split()); out.append((int(c), (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return out


def crop(im, cx, cy, half):
    H, W = im.shape[:2]; x0, y0 = int(cx - half), int(cy - half); pad = cv2.copyMakeBorder(im, int(half) + 2, int(half) + 2, int(half) + 2, int(half) + 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    c = pad[y0 + int(half) + 2:y0 + 3 * int(half) + 2, x0 + int(half) + 2:x0 + 3 * int(half) + 2]
    if c.size == 0 or c.shape[0] < 4 or c.shape[1] < 4 or not (0 <= cx <= W and 0 <= cy <= H): return None
    c = cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA if c.shape[0] > S else cv2.INTER_CUBIC)
    m = S // 4; cv2.rectangle(c, (m, m), (S - m, S - m), (0, 200, 255), 1)  # thin guide square = the cell in question
    return c


def score(name, b):
    best = 0.0
    for p in PRED.get(name, []):
        x0, y0, x1, y1 = max(b[0], p[0]), max(b[1], p[1]), min(b[2], p[2]), min(b[3], p[3]); i = max(0, x1 - x0) * max(0, y1 - y0)
        u = (b[2] - b[0]) * (b[3] - b[1]) + (p[2] - p[0]) * (p[3] - p[1]) - i
        if i / u >= 0.3: best = max(best, p[4])
    return best


if __name__ == '__main__':
    random.seed(7)
    ld = Y / 'LCM_1000x' / 'images' / 'test'; hd = Y / 'HCM_1000x' / 'images' / 'test'
    names = sorted(p.name for p in ld.iterdir() if (hd / p.name).exists())
    rings = [(n, b) for n in names for b in boxes('LCM', Path(n).stem, *cv2.imread(str(ld / n)).shape[1::-1]) if b[0] == 0]
    pick = random.sample(rings, 150); ctrl_imgs = random.sample(names, 30)
    items = [('ring', n, b) for n, b in pick]
    for n in ctrl_imgs:  # one random RBC per image that is not under any label
        li = cv2.imread(str(ld / n)); H, W = li.shape[:2]; c, rad, _ = find_rbc(li); bx = boxes('LCM', Path(n).stem, W, H)
        free = [(x, y, r) for (x, y), r in zip(c, rad) if not any(b[1] - r < x < b[3] + r and b[2] - r < y < b[4] + r for b in bx) and 2 * r < x < W - 2 * r and 2 * r < y < H - 2 * r]
        if free: x, y, r = random.choice(free); items.append(('control', n, (-1, x - r, y - r, x + r, y + r)))
    random.shuffle(items); key = []; cache = {}
    for i, (typ, n, b) in enumerate(items, 1):
        li = cv2.imread(str(ld / n)); hi = cv2.imread(str(hd / n))
        if n not in cache: cache[n] = register(hi, li)
        M, ninl = cache[n]; cx, cy = (b[1] + b[3]) / 2, (b[2] + b[4]) / 2; half = max(b[3] - b[1], b[4] - b[2])
        right = crop(li, cx, cy, half)
        if M is not None and ninl >= 25:
            Mi = np.linalg.inv(M); hx, hy, _ = Mi @ np.array([cx, cy, 1.0]); sc = 1 / np.sqrt(abs(np.linalg.det(M[:2, :2]))); left = crop(hi, hx, hy, half * sc)
        else:
            left = None
        if left is None:
            left = np.full((S, S, 3), 230, np.uint8); cv2.putText(left, 'no match', (40, S // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        pair = np.hstack([left, np.full((S, 8, 3), 255, np.uint8), right]); cv2.imwrite(str(OUT / 'crops' / f'{i:03d}.png'), pair)
        key.append({'id': i, 'type': typ, 'image': n, 'x0': round(b[1]), 'y0': round(b[2]), 'x1': round(b[3]), 'y1': round(b[4]),
                    'model_score': round(score(n, b[1:]), 3), 'reg_inliers': ninl})
    with open(OUT / 'key.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
    print('crops:', len(key), ' rings:', sum(k['type'] == 'ring' for k in key), ' controls:', sum(k['type'] == 'control' for k in key), ' VIS CROPS DONE')
