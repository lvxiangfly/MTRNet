"""
Aggregate per-run metrics into Mean +/- SD and 95% Confidence Intervals
(reviewer point 1 reporting requirement).

Reads results/runs.csv (produced by train_multiseed.py) and prints a table
ready to paste into the manuscript, plus a machine-readable results/summary.json.

95% CI uses the Student-t interval (appropriate for small n=3..5):
    CI = mean +/- t_{0.975, n-1} * SD / sqrt(n)
"""
import csv, json, math
from statistics import mean, stdev
from scipy import stats

METRICS = ["test_acc", "macro_f1", "ORR", "FRR"]
PRETTY = {"test_acc": "Accuracy", "macro_f1": "Macro-F1",
          "ORR": "OOD Rejection Rate", "FRR": "False Rejection Rate"}


def ci95(values):
    n = len(values)
    m = mean(values)
    sd = stdev(values) if n > 1 else 0.0
    if n > 1:
        tcrit = stats.t.ppf(0.975, df=n - 1)
        half = tcrit * sd / math.sqrt(n)
    else:
        half = 0.0
    return m, sd, (m - half, m + half)


def main(path="results/runs.csv"):
    rows = list(csv.DictReader(open(path)))
    n = len(rows)
    print(f"Runs: {n}\n")
    summary = {"n_runs": n, "metrics": {}}
    print(f"{'Metric':<22}{'Mean':>10}{'SD':>10}{'95% CI':>24}")
    print("-" * 66)
    for mtr in METRICS:
        vals = [float(r[mtr]) for r in rows]
        m, sd, (lo, hi) = ci95(vals)
        # metrics are fractions; present as percentages
        print(f"{PRETTY[mtr]:<22}{m*100:>9.2f}%{sd*100:>9.2f}%   [{lo*100:>6.2f}, {hi*100:>6.2f}]")
        summary["metrics"][mtr] = {
            "mean_pct": round(m*100, 2), "sd_pct": round(sd*100, 2),
            "ci95_pct": [round(lo*100, 2), round(hi*100, 2)],
            "raw": vals,
        }
    json.dump(summary, open("results/summary.json", "w"), indent=2)
    print("\nSaved -> results/summary.json")
    print("\nPaste-ready (Mean +/- SD [95% CI]):")
    for mtr in METRICS:
        s = summary["metrics"][mtr]
        print(f"  {PRETTY[mtr]}: {s['mean_pct']:.2f} +/- {s['sd_pct']:.2f}% "
              f"[{s['ci95_pct'][0]:.2f}, {s['ci95_pct'][1]:.2f}]")


if __name__ == "__main__":
    main()
