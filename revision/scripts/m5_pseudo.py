import os as _os  # paths: set M5_ROOT (data, results, logs) and the Python of each environment
_M5_ROOT = _os.environ.get("M5_ROOT", "."); _HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.abspath(_os.path.join(_HERE, "..", ".."))
_PY_RFDETR = _os.environ.get("PY_RFDETR", "python"); _PY_YOLOV8 = _os.environ.get("PY_YOLOV8", "python")
# Step 1 of unpaired self-training: teacher = baseline RF-DETR (HCM-only). Predict on LCM train images (treated as UNPAIRED, unlabelled).
# Official LCM train labels are used ONLY here, to report pseudo-label quality (analysis), never for training or selection.
import json, sys, subprocess, numpy as np
from pathlib import Path
from PIL import Image
ROOT = Path(_M5_ROOT); Y = ROOT / 'data' / 'yolo' / 'LCM_1000x'; OUT = ROOT / 'results' / 'pseudo'; OUT.mkdir(exist_ok=True)
N = ['ring', 'troph', 'schiz', 'gamet']


def free_mb():
    u, t = (int(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip().split(','))
    return t - u


def iou(b, P):
    x0 = np.maximum(b[0], P[:, 0]); y0 = np.maximum(b[1], P[:, 1]); x1 = np.minimum(b[2], P[:, 2]); y1 = np.minimum(b[3], P[:, 3])
    i = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None); return i / ((b[2] - b[0]) * (b[3] - b[1]) + (P[:, 2] - P[:, 0]) * (P[:, 3] - P[:, 1]) - i)


if __name__ == '__main__':
    RUN = sys.argv[1] if len(sys.argv) > 1 else 'rf_small_1000x_1280_s42'; pf = OUT / (sys.argv[2] if len(sys.argv) > 2 else 'rf_base_LCMtrain.json')
    if not pf.exists():
        if free_mb() < 4000: print('not enough free GPU memory:', free_mb(), 'MB'); sys.exit(1)
        import rfdetr
        m = rfdetr.RFDETRSmall(pretrain_weights=str(ROOT / 'results' / RUN / 'train' / 'checkpoint_best_total.pth'), num_classes=4, resolution=1280)
        res = {}
        for i, p in enumerate(sorted((Y / 'images' / 'train').iterdir())):
            d = m.predict(Image.open(p).convert('RGB'), threshold=0.05)
            res[p.name] = np.c_[np.asarray(d.xyxy).reshape(-1, 4), np.asarray(d.confidence).reshape(-1), np.asarray(d.class_id).reshape(-1)].round(2).tolist()
            if i % 200 == 0: print('pred', i, flush=True)
        json.dump(res, open(pf, 'w'))
    res = json.load(open(pf)); gt = {}
    for name in res:
        W, H = Image.open(Y / 'images' / 'train' / name).size; lf = Y / 'labels' / 'train' / (Path(name).stem + '.txt'); g = []
        for l in (lf.read_text().split('\n') if lf.exists() else []):
            if l.strip(): c, cx, cy, w, h = map(float, l.split()); g.append([int(c), (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
        gt[name] = g
    print('official LCM train boxes per stage:', {N[k]: sum(b[0] == k for g in gt.values() for b in g) for k in range(4)})
    for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        kept = np.zeros(4, int); correct = np.zeros(4, int); found = np.zeros(4, int)
        for name, preds in res.items():
            P = np.array([p for p in preds if p[4] >= th]).reshape(-1, 6); G = gt[name]; used = set()
            for p in P:
                k = int(p[5]); kept[k] += 1
                if G:
                    o = iou(p[:4], np.array([g[1:] for g in G]));
                    for j in np.argsort(-o):
                        if o[j] < 0.5: break
                        if j not in used and G[j][0] == k: used.add(j); correct[k] += 1; break
            for j in used: found[G[j][0]] += 1
        tot = {k: sum(b[0] == k for g in gt.values() for b in g) for k in range(4)}
        print(f'conf>={th}: ' + '  '.join(f'{N[k]} kept {kept[k]} right {correct[k] / max(kept[k], 1):.0%} covers {found[k] / max(tot[k], 1):.0%}' for k in range(4)), flush=True)
