# Cross-microscope malaria detection: label transfer, size-matched cross-dataset testing and test-independent model selection

Code for the paper *"Transformer-based malaria parasite detection on low-cost microscopes: label transfer,
size-matched cross-dataset testing and test-independent model selection"* (A. S. Tarawneh, under review).
The revision of the paper uses the release tagged **`bspc-r1`**; see [`revision/README.md`](revision/README.md) for a
map from every table and figure to the command, scorer, split files and per-seed outputs that produced it.

Detectors trained on images from an expensive microscope (HCM) lose much of their accuracy on a low-cost one (LCM).
This repository re-evaluates that problem on **M5-Malaria** with test-independent model selection, provides
baselines and a label-transfer strategy for paired images, and adds a cross-acquisition test on **BBBC041** and a
cross-dataset test between the two.

| | What it contains |
|---|---|
| `m5mal/data` | dataset preparation for M5-Malaria and BBBC041; HCM&rarr;LCM label transfer (SIFT + RANSAC) |
| `m5mal/aug` | CodaMal's YOLOv5 augmentation baked into a COCO dataset, so RF-DETR trains on the same images |
| `m5mal/train` | RF-DETR and YOLOv8 training with checkpoint selection on validation data only |
| `m5mal/eval` | a line-for-line re-implementation of CodaMal's metric, scoring, cross-dataset inference, size factors from training labels, predictions on any split |
| `m5mal/stats` | seed-level tests and a paired bootstrap over test slides or test images |
| `m5mal/viz` | the qualitative figures (images chosen by rule, not by hand) |
| `configs/codamal` | YOLOv5/CodaMal data files; the `*_fair.yaml` ones select checkpoints on HCM validation, not on the test set |
| `configs/splits` | the BBBC041 80/10/10 split used in the revision (image names per part) |
| `third_party/codamal` | downloads CodaMal and applies the fixes needed to run it |
| `revision/` | the scripts of the revision exactly as run, and a table-by-table reproduction guide |
| `results/` | per-seed scores behind every table (`results/revision/` for the revised paper) |

Prediction files of every run in the main tables are attached to the GitHub release `bspc-r1` (too large for git).

## Test-independent model selection

1. **Checkpoints are chosen without test data**: on HCM validation images for M5, on the validation part of the
   80/10/10 split of the training images for BBBC041. CodaMal's released configuration (`data/m5_1000xa.yaml`) puts
   the LCM *test* set in YOLOv5's `val`, so the test set chooses the kept epoch; our `*_fair.yaml` files do not.
2. **The detector configuration follows a fixed rule**: the training recipe of the published baselines (640-pixel
   input and CodaMal's YOLOv5 augmentation), changing only the detector.
3. **Five seeds** per method, reported as mean &plusmn; SD with 95% intervals, plus a bootstrap over test slides.
4. **One metric**: every detector is scored with `m5mal/eval/metric.py`, which reproduces CodaMal's YOLOv5 v7.0
   evaluation (class-aware NMS 0.6, conf &ge; 0.001, max 300 boxes, IoU-sorted matching, 101-point AP, mean over
   stages present).

## Installation

Three environments were used, because RF-DETR, CodaMal's YOLOv5 and Ultralytics pin different library versions
(revision: rfdetr 1.11.2 with PyTorch 2.14.1; Ultralytics 8.3.151 with PyTorch 2.5.1; one NVIDIA RTX A4000, 16 GB).

```bash
pip install -r requirements/rfdetr.txt        # RF-DETR, scoring, statistics, figures
pip install -r requirements/yolov5.txt        # CodaMal / YOLOv5 baselines (separate environment)
pip install -r requirements/yolov8.txt        # YOLOv8s baseline (separate environment)
python third_party/codamal/setup_codamal.py   # downloads CodaMal and applies the documented fixes
```

Tell the code where things live, either in `configs/paths.yaml` or with environment variables:

```bash
export M5_DATA_ROOT=/path/to/data          # written by m5mal.data
export M5_RESULTS_ROOT=/path/to/runs       # one folder per training run
export M5_CODAMAL_DIR=/path/to/CodaMal     # patched CodaMal checkout
```

## Data

The datasets are **not** redistributed here; download them from their authors:

* **M5-Malaria** (Sultani et al., CVPR 2022): <https://github.com/intelligentMachines-ITU/LowCostMalariaDetection_CVPR_2022>
* **BBBC041** (*P. vivax*, Broad Bioimage Benchmark Collection): <https://bbbc.broadinstitute.org/BBBC041>

```bash
python -m m5mal.data.m5 --raw /path/to/M5               # YOLO, COCO and CodaMal layouts + data yaml files
python -m m5mal.data.bbbc041 --raw /path/to/malaria     # same for BBBC041 (official test = separate acquisition)
python -m m5mal.data.label_transfer --mag 1000x         # paired setting: HCM labels mapped onto LCM images
```

The BBBC041 80/10/10 split of the revision is listed in `configs/splits/`; `revision/scripts/mk_rev_data.py` builds
it. The YOLOv5/CodaMal data files are in `configs/codamal/`; replace `<M5_DATA_ROOT>` in their `path:` line.

## Reproducing the paper

Seeds: RF-DETR 42, 1, 2, 3, 4 (the package has no default seed); YOLO models and CodaMal 0, 1, 2, 3, 4.
Every run writes its detections, which are scored with

```bash
python -m m5mal.eval.score --protocol m5_1000x|m5_400x|bbbc|bbbc_r RUN_DIR [RUN_DIR ...]
```

**Our model (RF-DETR + baked YOLOv5 augmentation)**

```bash
python -m m5mal.aug.v5aug --passes 8 --name HCM_1000x_v5aug --source HCM/train/1000x
python -m m5mal.train.rfdetr_run --dataset HCM_1000x_v5aug --protocol m5_1000x --seed 42
# paired setting (label transfer)
python -m m5mal.aug.v5aug --passes 4 --name HCM_1000x_v5augxfer --source HCM/train/1000x LCMxfer/train/1000x
python -m m5mal.train.rfdetr_run --dataset HCM_1000x_v5augxfer --protocol m5_1000x --seed 42
```

**Baselines** (run inside the patched CodaMal folder with the data files from `configs/codamal/`)

```bash
# YOLOv5m, CodaMal recipe; m5_xfer_fair.yaml = + label transfer, m5_oracle_fair.yaml = official LCM labels,
# m5_400x_fair.yaml / m5_400x_xfer_fair.yaml = 400x, bbbc_r_fair.yaml = BBBC041 80/10/10
python train.py --data configs/codamal/m5_fair.yaml --epochs 60 --weights yolov5m.pt --img 640 \
    --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --batch-size 32 --seed 0 --name base_fair_s0
# CodaMal (contrastive, paired images); batch 16 fits in 16 GB (batch 32 needs PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
python train_contrastive.py --data configs/codamal/m5_fair.yaml --epochs 60 --weights yolov5m.pt \
    --img 640 --cfg models/yolov5m.yaml --cache ram --hyp config.yaml --batch-size 16 --seed 0 --name codamal_s0_bs16
# YOLOv8s (revision runs: M5 with default or YOLOv5 augmentation, and BBBC041 80/10/10)
python revision/scripts/m5_v8s_rev.py m5 default 0        # or: m5 v5aug 0 / bbbc_r default 0
```

**Cross-dataset test** (factors from training labels only: 0.65 for M5&rarr;BBBC041, 1.39 for BBBC041&rarr;M5)

```bash
python -m m5mal.eval.size_calib                                   # prints the two factors
python -m m5mal.eval.cross_dataset --model rf --weights RUN/train/checkpoint_best_total.pth --pad-square \
    --target bbbc --scale 0.65 --out RUNS/cross/bbbc/rf_nolcm_s42_x0.65
python -m m5mal.eval.cross_yolov5 --weights RUN/weights/best.pt --target bbbc --scale 0.65 --out RUNS/cross/bbbc/v5m_s1_x0.65
python -m m5mal.eval.score --protocol bbbc RUNS/cross/bbbc/*
```

**Statistics, test-set-selection effect and figures**

```bash
python -m m5mal.stats.bootstrap --protocol m5_1000x --key LCM --unit slide \
    --a "RF-DETR=RUNS/rf_small_1000x_v5aug_640_s*" --b "YOLOv5m=RUNS/selpreds/v5m_s?" --json out.json
python -m m5mal.eval.codamal_epochs RUNS/codamal_ep_s0_bs16      # test-selected vs validation-selected epoch
python -m m5mal.viz.fig_compare --help                           # side-by-side detections, rule-based image choice
python -m tests.reproduce_scores $M5_RESULTS_ROOT                # re-score saved predictions (submitted version)
```

## Main results of the revision (mAP@0.5, mean &plusmn; SD over five seeds, test-independent selection)

| Setting | YOLOv5m (CodaMal recipe) | CodaMal | RF-DETR (ours) |
|---|---|---|---|
| M5 1000&times;, no LCM images | 46.3 &plusmn; 4.6 | &ndash; | **52.8 &plusmn; 1.7** |
| M5 1000&times;, paired LCM images (+ label transfer for YOLOv5m and ours) | 62.2 &plusmn; 1.6 | 45.6 &plusmn; 1.7 | **66.4 &plusmn; 1.3** |
| M5 400&times;, no LCM images | 43.2 &plusmn; 3.4 | &ndash; | **49.1 &plusmn; 0.9** |
| M5 400&times;, paired LCM images | 49.2 &plusmn; 1.7 | 47.0 &plusmn; 3.1 | **51.5 &plusmn; 1.7** |
| BBBC041 80/10/10, held-out / official test | 68.6 / 32.5 | &ndash; | **77.3 / 39.1** |
| M5 &rarr; BBBC041 official test | 35.1 &plusmn; 1.8 | 39.8 &plusmn; 2.3 | **43.2 &plusmn; 1.7** |
| BBBC041 &rarr; M5 LCM | 7.1 &plusmn; 2.4 | &ndash; | **16.6 &plusmn; 2.5** |

Per-seed values are in `results/revision/` (see `revision/README.md`). The numbers of the submitted version are kept
in `results/per_seed.csv` and `results/cross_seed.csv`.

## Citation

```bibtex
@article{tarawneh_m5_crossmicroscope,
  author  = {Tarawneh, Ahmad S.},
  title   = {Transformer-based malaria parasite detection on low-cost microscopes: label transfer,
             size-matched cross-dataset testing and test-independent model selection},
  journal = {Under review},
  year    = {2026}
}
```

Please also cite M5-Malaria (Sultani et al., CVPR 2022), BBBC041 (Ljosa et al., Nature Methods 2012),
CodaMal (Dave et al., IEEE ICIP 2024) and RF-DETR (Robinson et al., ICLR 2026).

## License

AGPL-3.0 (see `LICENSE`), compatible with the YOLOv5 and Ultralytics code this project builds on.
CodaMal is downloaded from its authors and keeps its own license.
