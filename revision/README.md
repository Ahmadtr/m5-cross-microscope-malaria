# Revision `bspc-r1`: where every number comes from

This folder documents the experiments of the revised paper. `scripts/` holds the scripts as they were run, with
machine-specific paths replaced by settings. Before running them, set these environment variables:

| Variable | Meaning |
|---|---|
| `M5_ROOT` | project folder holding `data/`, `results/`, `logs/` and the CodaMal checkout (`codamal/CodaMal`) |
| `M5_REPO` | this repository (batch files only; the Python scripts find it themselves) |
| `PY_RFDETR`, `PY_YOLOV8`, `PY_CODAMAL` | the Python executable of each environment in `requirements/` |

In the result files, `<M5_ROOT>` marks where that folder was. The `rev_*.bat` files are the Windows batch files that ran the experiments (each writes its own log), and
the `gen_*.py` files generated them. Run folders named below are the folders that hold each run's detections.

**Prediction files.** The detections of every run behind the tables are attached to the GitHub release `bspc-r1`
(one zip per group; see the release notes). Unzip them into a results root and point `M5_RESULTS_ROOT` there.

**Scorer.** Every number is computed with `python -m m5mal.eval.score` (or `m5mal.eval.score.score_run` from Python),
the line-for-line reimplementation of CodaMal's YOLOv5 v7.0 evaluation. Protocol keys: `m5_1000x` (`HCM`, `LCM`
test), `m5_400x`, `m5_1000x_hcmval` (`HCMVAL`), `bbbc` (old split: `VAL`, `LCM` = official test) and `bbbc_r`
(80/10/10 split: `VAL` = checkpoint selection, `SAMTEST` = held-out same-acquisition test, `LCM` = official test).

## Tables

| Paper | Content | Per-seed results | Produced by |
|---|---|---|---|
| Table 1 | images and boxes per stage | `results/revision/data_facts.json` | `scripts/data_facts.py` |
| Table 2 | M5-Malaria, 1000&times; and 400&times; | `results/revision/m5_table2_scores.json` (every row, per seed, checked against the paper) | training: `rev_train1.bat`, `rev_train2*.bat`; YOLOv5/CodaMal detections at the HCM-validation checkpoint: `rev_dump2.bat`, `rev_dump5.bat`; scoring: `scripts/score_table2.py`; YOLOv8s: `scripts/m5_v8s_rev.py`, `scripts/score_v8s_m5.py` |
| Table 2, CodaMal selection rule | test-selected vs HCM-validation-selected epoch on the same runs | `results/revision/epoch_selection.json`, `results/revision/per_epoch/*.csv` | `scripts/epochs_valonly.py`, `scripts/check_epoch_align.py` (logged vs re-scored, max difference 0.11) |
| Table 3 | BBBC041 80/10/10, held-out and official test | `results/revision/final_scores.json` (`bbbc_*`) | split: `scripts/mk_rev_data.py`, lists in `configs/splits/`; scoring: `scripts/final_scores.py` |
| Table 4 | cross-dataset, all four stages, &plusmn;15% factors, no size matching | `results/revision/final_scores.json` (`x_*`, `y_*`), `cross2_scores.json`, `cross_scores_*.json` | factors: `python -m m5mal.eval.size_calib`; inference: `rev_cross.bat`, `rev_cross2.bat` (`gen_cross2.py`); tiles: `scripts/tile_check.py`; scoring: `scripts/score_cross2.py`, `scripts/final_scores.py` |
| Table 5 | primary and secondary comparisons | `results/revision/bootstrap/*.json` (every stage, ring+trophozoite mean, differences) | `python -m m5mal.stats.bootstrap` (commands in `scripts/` and below); slides: `scripts/slide_inventory.py` |
| Table 6 | ablation and test-independent checks of the configuration | `results/revision/hcmval_scores.json` (HCM validation), `results/revision/proxy_scores.json` (transfer-based validation) | `rev_hcmval.bat`, `scripts/rev_proxy_score.py`, `scripts/preflight_proxy.py`; LCM-style augmentation: `scripts/m5_make_aug.py`; self-training: `scripts/m5_pseudo.py`, `scripts/m5_build_st.py`; default-augmentation runs: `scripts/m5_train.py` |
| Table 7 | parameters, GFLOPs, inference time | `results/revision/efficiency.jsonl`, `efficiency_flops.jsonl` | `scripts/bench_eff.py` (`rev_bench.bat`) |

## Figures and other numbers

| Paper | Produced by |
|---|---|
| Figure 3 (checkpoint selection per epoch) | `scripts/fig_selection.py` from `results/revision/per_epoch/*.csv` and `epoch_selection.json` |
| Figures 4&ndash;6 (examples) | `python -m m5mal.viz.fig_compare` (rule-based image choice; Fig. 6 uses `--exclude` with the images of Fig. 5); BBBC041 panels use, per detector, the seed with the median official-test score |
| Section 5.3 operating point; Clinical relevance (image-level sensitivity, counts); extra boxes on the same cell | `scripts/operating_point.py` &rarr; `results/revision/operating_point.json`; thresholds fixed on source validation data (BBBC041 validation split; M5 HCM validation, dumps by `rev_dump4.bat`) |
| Visibility review | `scripts/m5_vis_crops.py`, `scripts/m5_vis_xlsx.py`; answers and key in `results/revision/vis_review/` |
| YOLOv8s on M5 (Section 5.6) | `scripts/m5_v8s_rev.py`, `scripts/score_v8s_m5.py` &rarr; `results/revision/v8s_m5_scores.json` |
| Data facts (70 dropped boxes, median box sides, label-transfer box counts, tile overlaps) | `scripts/data_facts.py` (writes `data_facts.json`), `scripts/tile_check.py` (writes `tile_check.json`) |
| Software versions | `scripts/env_versions.py` |

## Example: one primary comparison

```bash
python -m m5mal.stats.bootstrap --protocol m5_1000x --key LCM --unit slide --B 2000 \
    --a "RF-DETR+transfer=$M5_RESULTS_ROOT/rf_small_1000x_v5augxfer_640_s*" \
    --b "CodaMal=$M5_RESULTS_ROOT/revision/selpreds/codamal_s*" --json p1_transfer_vs_codamal.json
```
