# MTRNet: Knowledge-Guided Multi-Task Learning with Cascade Out-of-Distribution Rejection for Rice Leaf Disease Diagnosis

Code, configurations, seeds, out-of-distribution (OOD) test images, and results
for the paper *"Knowledge-Guided Multi-Task Learning with Cascade
Out-of-Distribution Rejection for Rice Leaf Disease Diagnosis"* (PLOS ONE).

This repository is provided for full reproducibility, in response to the
reviewers' data-availability requests. It contains the complete hyper-parameter
configuration, explicit random-seed tracking, the 1,000 OOD environmental-noise
images, and all training / inference / evaluation scripts.

## Repository layout
```
hyperparameters.yaml     # full, explicit hyper-parameter configuration
SEEDS.md                 # random-seed tracking (seeds 0-4) + per-seed metrics
requirements.txt         # Python dependencies
code/                    # reproducible training / inference / evaluation pipeline
  expert_matrix.py         # Expert Knowledge Matrix (Table 1) + attribute mapping
  mtrnet_model.py          # ResNet-50 + 4 heads (diagnosis/shape/color/location)
  dataset.py               # data loading + auto attribute labels + transforms
  cascade_inference.py     # Bio-Grey Filter + Visual Consistency Check; ORR & FRR
  train_multiseed.py       # multi-seed / 5-fold training (per-run Acc/F1/ORR/FRR)
  aggregate_metrics.py     # Mean ± SD + 95% CI (Student-t)
  run_frr.py               # FRR (+ ORR check) on a fixed test set
  gradcam_location.py      # Grad-CAM for the Location branch (Fig 8)
  loss_weight_sweep.py     # attribute-weight sweep {0.25, 0.5, 1.0}
  make_fig8_highres.py     # 300-DPI Grad-CAM figure generation
  check_setup.py           # environment / data preflight
original_project/        # the exact original training/inference scripts
data/
  OOD/                     # the 1,000 OOD environmental-noise images (negatives)
  RiceDiseaseDataset/      # (see note below) the 5,932 positive images, 4 classes
models/
  multitask_best_model.pth # released trained checkpoint
results/
  runs.csv                 # per-seed metrics (5 seeds)
  summary.json             # aggregated Mean/SD/95% CI
  RESULTS.md               # results tables (robustness + loss sweep + reference split)
  Fig8_GradCAM.png         # Grad-CAM figure
```

## Reproduce the main results
```bash
pip install -r requirements.txt

# 1) Multi-seed robustness (Table 3): Accuracy/Macro-F1/ORR/FRR Mean ± SD + 95% CI
python code/train_multiseed.py --mode seed --seeds 0 1 2 3 4 \
    --rdd_root data/RiceDiseaseDataset --end_root data/OOD
python code/aggregate_metrics.py

# 2) FRR + ORR of the released checkpoint on a fixed split
python code/run_frr.py --ckpt models/multitask_best_model.pth \
    --test_dir data/RiceDiseaseDataset/test --noise_dir data/OOD

# 3) Grad-CAM figure (Fig 8)
python code/gradcam_location.py --ckpt models/multitask_best_model.pth \
    --rdd_root data/RiceDiseaseDataset

# 4) Loss-weight sweep (reviewer #6)
python code/loss_weight_sweep.py --rdd_root data/RiceDiseaseDataset --seed 0
```

## Key results (5 random seeds)
| Metric | Mean ± SD | 95% CI |
|---|---|---|
| Accuracy | 100.00 ± 0.00% | [100.00, 100.00] |
| Macro-F1 | 100.00 ± 0.00% | [100.00, 100.00] |
| ORR | 78.16 ± 0.57% | [77.45, 78.87] |
| FRR | 8.22 ± 1.46% | [6.40, 10.03] |

## Data availability
The image datasets and the trained model are archived on **Figshare: https://doi.org/10.6084/m9.figshare.33065840**
(they are too large for GitHub). The archive `mtrnet_data_model.zip` contains:
- `RiceDiseaseDataset/` — 5,932 positive images (train/val/test × 0_Blast/1_BrownSpot/2_Blight/3_Tungro)
- `OOD/` — the 1,000 out-of-distribution environmental-noise images (negatives)
- `models/multitask_best_model.pth` — the trained MTRNet checkpoint

To reproduce, download the archive from Figshare and place `RiceDiseaseDataset/`
and `OOD/` under `data/`, and the checkpoint under `models/`.

## Citation
Please cite the PLOS ONE article once published.


## Revision 3: near-duplicate analysis and source-aware cross-validation

The public rice dataset (Sethy, Mendeley Data 2020, doi:10.17632/fwcj7stb8r.1) consists of
rotated/flipped copies of ~321 source photographs, so image-level splits leak near-duplicates
into the test set. The following scripts reproduce the leakage analysis and the source-aware
evaluation reported in the paper (edit the `ROOT` / path constants at the top of each script).

```
source_groups_folds.csv      # image -> near-duplicate group -> bin (10 class-stratified bins)
code/r3_extract.py           # dihedral-invariant pHash, Stage I ratios, reference-model predictions
code/r3_verify_dups.py       # pixel-level verification of near-duplicate matches (+ montage)
code/r3_groups.py            # near-duplicate clustering (Hamming <= 4 / 8 / 12)
code/r3_make_folds.py        # builds source_groups_folds.csv
code/r3_analyze.py           # CIS ablation + threshold-selection (tuning vs held-out) analysis
code/r3_compute_cost.py      # parameters, MACs/FLOPs, CPU latency
code/r3_fig5.py              # Fig 5 (Bio-Grey Filter sensitivity)
code/train_groupkfold.py     # source-aware 5-fold CV training (fold k: test bins {2k,2k+1}, val bin 2k+2)
code/kaggle_r3.ipynb         # notebook used to run train_groupkfold.py on a Kaggle T4 GPU
code/r3_aggregate_gkf.py     # Mean ± SD + 95% CI, pooled confusion matrix, MSP baseline
results/r3_source_aware_cv/  # per-fold metrics (json) and all held-out predictions (npz)
results/r3_analyses/         # aggregated results used in the paper and S1 Appendix
```

```bash
python code/train_groupkfold.py --rdd_root data/RiceDiseaseDataset --end_root data/OOD     --folds_csv source_groups_folds.csv --folds 0 1 2 3 4 --w_attr 0.5 --tag mtl
python code/r3_aggregate_gkf.py
```

Source-aware 5-fold CV (mean ± SD): accuracy 96.32 ± 1.45%, macro-F1 96.43 ± 1.34%,
ORR 77.78 ± 0.63%, FRR 8.29 ± 2.83%.
