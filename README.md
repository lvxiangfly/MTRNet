# MTRNet: A Knowledge-Guided Multi-Task Framework for Robust and Interpretable Rice Disease Diagnosis

Code, configurations, seeds, out-of-distribution (OOD) test images, and results
for the paper *"A Knowledge-Guided Multi-Task Framework for Robust and
Interpretable Rice Disease Diagnosis in Open-Field Scenarios"* (PLOS ONE).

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
