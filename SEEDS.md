# Random Seed Tracking

All robustness results are averaged over **five independent random seeds**: `0, 1, 2, 3, 4`.

For each seed, the seed is applied to Python `random`, NumPy, and PyTorch
(`torch.manual_seed`, `torch.cuda.manual_seed_all`), with
`cudnn.deterministic=True` and `cudnn.benchmark=False` (see `set_seed()` in
`code/train_multiseed.py`). The seed also drives the stratified 8:1:1 re-split of
the pooled 5,932 images (`train_test_split(..., random_state=seed)`).

## Per-seed results (also in results/runs.csv)

| seed | val_acc | test_acc | macro_f1 | ORR   | FRR    |
|------|---------|----------|----------|-------|--------|
| 0    | 1.000   | 1.000    | 1.000    | 0.780 | 0.0690 |
| 1    | 1.000   | 1.000    | 1.000    | 0.777 | 0.0724 |
| 2    | 1.000   | 1.000    | 1.000    | 0.786 | 0.1061 |
| 3    | 1.000   | 1.000    | 1.000    | 0.776 | 0.0842 |
| 4    | 1.000   | 1.000    | 1.000    | 0.789 | 0.0791 |

## Reproduce
```bash
python code/train_multiseed.py --mode seed --seeds 0 1 2 3 4 \
    --rdd_root data/RiceDiseaseDataset --end_root data/OOD
python code/aggregate_metrics.py     # -> Mean ± SD + 95% CI
```
