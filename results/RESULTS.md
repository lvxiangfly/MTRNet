# Results

## Statistical robustness across 5 random seeds (Table 3 in the paper)

| Metric               | Mean (%) | SD (%) | 95% CI (%)        |
|----------------------|:--------:|:------:|:-----------------:|
| Accuracy             | 100.00   | 0.00   | [100.00, 100.00]  |
| Macro-F1             | 100.00   | 0.00   | [100.00, 100.00]  |
| OOD Rejection (ORR)  | 78.16    | 0.57   | [77.45, 78.87]    |
| False Rejection (FRR)| 8.22     | 1.46   | [6.40, 10.03]     |

95% CIs use the Student-t distribution (n = 5, df = 4).

## Loss-weight sweep (reviewer #6)

| W_attr | Val Accuracy (%) | Attribute Consistency (%) |
|:------:|:----------------:|:-------------------------:|
| 0.25   | 100.00           | 100.00                    |
| 0.50   | 100.00           | 100.00                    |
| 1.00   | 100.00           | 100.00                    |

Performance is insensitive to the attribute weight within {0.25, 0.5, 1.0};
0.5 is retained as a balanced default.

## Single reference split (released checkpoint `models/multitask_best_model.pth`)
- Test accuracy: 99.83% (594/595; the single error is a Rice Leaf Blast sample)
- ORR: 81.30% (813/1000; Stage I 763 + Stage II 50)
- FRR: 6.39% (38/595, all at Stage I)

This single split is superseded by the 5-seed mean reported in the paper.

## Cascade Inference System note
Stage I (Bio-Grey Filter) is image-based and model-independent: it rejects the
same 763/1000 (76.3%) OOD samples in every run. Stage II (Visual Consistency
Check) is model-dependent and adds a small, seed-varying number.
