"""Aggregate source-aware 5-fold CV results (Kaggle Session A) + offline analyses from saved predictions."""
import os, sys, json, glob, math
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from expert_matrix import EXPERT_RULES

D = os.path.join(os.path.dirname(__file__), "results", "r3_kaggle", "results_r3")
OUT = os.path.join(os.path.dirname(__file__), "results", "r3")
T975 = {4: 2.7764451051977987}
runs = [json.load(open(f))["result"] for f in sorted(glob.glob(os.path.join(D, "mtl_fold*.json")))]
P = [np.load(os.path.join(D, f"mtl_fold{r['fold']}_preds.npz"), allow_pickle=True) for r in runs]
assert len(runs) == 5


def agg(vals):
    v = np.array(vals, float) * 100; m, sd = v.mean(), v.std(ddof=1); h = T975[len(v) - 1] * sd / math.sqrt(len(v))
    return {"mean": round(m, 2), "sd": round(sd, 2), "ci95": [round(m - h, 2), round(m + h, 2)], "per_fold": [round(x, 2) for x in v]}


def cs(p):
    cls = p.argmax(1) if p.ndim == 2 else p
    return cls


res = {"n_folds": 5, "n_test_total": int(sum(r["n_test"] for r in runs))}
for k in ("test_acc", "macro_f1", "best_val_acc", "ORR_stage1_only", "ORR_vcc_only", "ORR_full",
          "FRR_stage1_only", "FRR_vcc_only", "FRR_full", "attr_consistency_test"):
    res[k] = agg([r[k] for r in runs])
res["train_minutes_mean"] = round(float(np.mean([r["train_minutes"] for r in runs])), 1)
res["gpu_ms_bs1_mean"] = round(float(np.mean([r["gpu_ms_bs1"] for r in runs])), 2)

cm = np.sum([np.array(r["confusion"]) for r in runs], axis=0)
names = ["Leaf Blast", "Brown Spot", "Bacterial Leaf Blight", "Tungro"]
res["pooled_confusion"] = cm.tolist()
res["pooled_accuracy"] = round(float(np.trace(cm) / cm.sum() * 100), 2)
res["per_class"] = {n: {"recall": round(cm[i, i] / cm[i].sum() * 100, 2), "precision": round(cm[i, i] / cm[:, i].sum() * 100, 2)}
                    for i, n in enumerate(names)}

# Offline: consistency of wrong predictions, VCC among Stage-I survivors, MSP comparison
wrong_cs3, wrong_n, s1pass, vcc_extra = 0, 0, [], []
msp = {"ORR_msp_only_matchedFRR": [], "ORR_stage1_plus_msp_matchedFRR": [], "FRR_stage1_plus_msp_matchedFRR": [],
       "msp_threshold": []}
rules = np.array([EXPERT_RULES[i] for i in range(4)])
BIO = np.load(os.path.join(OUT, "bio_ratios.npz"))
si = list(BIO["s_grid"]).index(60)
ood_ratio = {os.path.basename(str(p)): r for p, r in zip(BIO["ood_paths"], BIO["ood_ratio"][:, si])}
pos_ratio = {os.path.basename(str(p)).lower(): r for p, r in zip(BIO["pos_paths"], BIO["pos_ratio"][:, si])}


def consistent(d, s):
    c = d[f"{s}_prob"].argmax(1); r = rules[c]
    return (d[f"{s}_shape"] == r[:, 0]) & (d[f"{s}_color"] == r[:, 1]) & (d[f"{s}_loc"] == r[:, 2])


for r, d in zip(runs, P):
    y, yh = d["test_y"], d["test_prob"].argmax(1)
    cons = consistent(d, "test")
    wrong = yh != y; wrong_n += int(wrong.sum()); wrong_cs3 += int((cons & wrong).sum())
    o_s1 = np.array([ood_ratio[os.path.basename(str(p))] < 0.35 for p in d["ood_path"]])
    o_vcc = ~consistent(d, "ood")
    t_s1 = np.array([pos_ratio[os.path.basename(str(p)).lower()] < 0.35 for p in d["test_path"]])
    v_s1 = np.array([pos_ratio[os.path.basename(str(p)).lower()] < 0.35 for p in d["val_path"]])
    assert abs(o_s1.mean() - r["ORR_stage1_only"]) < 1e-9 and abs(t_s1.mean() - r["FRR_stage1_only"]) < 1e-9
    s1pass.append(int((~o_s1).sum())); vcc_extra.append(int((o_vcc & ~o_s1).sum()))
    # MSP threshold chosen on VALIDATION so that its false-rejection rate equals that of VCC on validation
    v_vcc_frr = float((~consistent(d, "val")).mean())
    vmsp = d["val_prob"].max(1)
    thr = float(np.quantile(vmsp, v_vcc_frr)) if v_vcc_frr > 0 else float(vmsp.min())
    o_msp = d["ood_prob"].max(1) < thr; t_msp = d["test_prob"].max(1) < thr
    msp["msp_threshold"].append(thr)
    msp["ORR_msp_only_matchedFRR"].append(float(o_msp.mean()))
    msp["ORR_stage1_plus_msp_matchedFRR"].append(float((o_s1 | o_msp).mean()))
    msp["FRR_stage1_plus_msp_matchedFRR"].append(float((t_s1 | t_msp).mean()))

res["misclassified_test_total"] = wrong_n
res["misclassified_passing_VCC(CS=3)"] = wrong_cs3
res["ood_passing_stage1_per_fold"] = s1pass
res["vcc_rejects_among_stage1_passed_per_fold"] = vcc_extra
res["vcc_rejects_among_stage1_passed_mean_pct"] = round(float(np.mean([v / s for v, s in zip(vcc_extra, s1pass)]) * 100), 1)
res["MSP_baseline"] = {k: (agg(v) if k != "msp_threshold" else [round(x, 4) for x in v]) for k, v in msp.items()}
json.dump(res, open(os.path.join(OUT, "gkf_summary.json"), "w"), indent=2)
print(json.dumps(res, indent=2))
