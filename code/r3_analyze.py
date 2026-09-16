"""
Round-3 revision analyses (reviewer 3, points 1 & 2) from the cached arrays of r3_extract.py.

  A. Near-duplicate leakage between train and val/test (dihedral-invariant pHash)
  B. OOD ablation: Stage I only / Stage II (VCC) only / full CIS, with FRR on the positive test set
  C. Threshold tuning vs. evaluation separation on the 1,000 OOD images (repeated 50/50 splits)
"""
import os, re, json
import numpy as np

sys_dir = os.path.dirname(__file__)
import sys; sys.path.insert(0, sys_dir)
from expert_matrix import EXPERT_RULES

R = os.path.join(sys_dir, "results", "r3")
S_ORIG, TAU_ORIG = 60, 0.35
report = {}


def popcount64(x):
    x = x.astype(np.uint64)
    c = np.zeros(x.shape, dtype=np.uint8)
    for sh in range(0, 64, 8):
        c += POP8[((x >> np.uint64(sh)) & np.uint64(255)).astype(np.uint8)]
    return c


POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# ---------------------------------------------------------------- A. near-duplicates
ph = np.load(os.path.join(R, "phash.npz"))
split, H = ph["split"], ph["hash"]
tr = np.where(split == "train")[0]
A = {}
for sp in ("val", "test"):
    idx = np.where(split == sp)[0]
    mind = np.empty(len(idx), dtype=np.int32)
    for k, i in enumerate(idx):
        # query identity hash vs all 8 dihedral variants of every training image
        d = popcount64(H[tr] ^ H[i, 0]).min(axis=1)
        mind[k] = d.min()
    A[sp] = {"n": int(len(idx)), **{f"hamming<={t}": int((mind <= t).sum()) for t in (0, 4, 8, 10, 12)},
             "median_min_distance": float(np.median(mind))}
    np.save(os.path.join(R, f"mind_{sp}.npy"), mind)

# Whole-pool clustering at a conservative threshold (<=8/64): how many distinct source images?
n = len(H)
parent = np.arange(n)


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


for i in range(n):
    d = popcount64(H[i + 1:] ^ H[i, 0]).min(axis=1) if i + 1 < n else np.array([])
    for j in np.where(d <= 8)[0] + i + 1:
        ra, rb = find(i), find(j)
        if ra != rb:
            parent[rb] = ra
roots = np.array([find(i) for i in range(n)])
A["clusters_hamming<=8"] = int(len(np.unique(roots)))
A["cluster_size_max"] = int(np.bincount(np.unique(roots, return_inverse=True)[1]).max())
report["A_near_duplicates"] = A

# ---------------------------------------------------------------- B. OOD ablation (released checkpoint)
br = np.load(os.path.join(R, "bio_ratios.npz"))
pr = np.load(os.path.join(R, "preds.npz"))
EXCLUDE = set()  # all 1,000 OOD images are used
keep = np.array([os.path.basename(p) not in EXCLUDE for p in br["ood_paths"]])
s_grid = list(br["s_grid"])
si = s_grid.index(S_ORIG)


def cs(cls, shp, col, loc):
    rules = np.array([EXPERT_RULES[int(c)] for c in cls])
    return (shp == rules[:, 0]).astype(int) + (col == rules[:, 1]) + (loc == rules[:, 2])


ood_s1_rej = br["ood_ratio"][keep, si] < TAU_ORIG
ood_vcc_rej = (cs(pr["ood_cls"], pr["ood_shape"], pr["ood_color"], pr["ood_loc"]) < 3)[keep]
pos_idx = pr["pos_idx"]
pos_split = br["pos_split"][pos_idx]
pos_ratio = br["pos_ratio"][pos_idx]
pos_vcc_rej = cs(pr["pos_cls"], pr["pos_shape"], pr["pos_color"], pr["pos_loc"]) < 3
te = pos_split == "test"
va = pos_split == "val"
pos_s1_rej = pos_ratio[:, si] < TAU_ORIG


def row(o, p):
    return {"ORR": float(o.mean()), "rejected": int(o.sum()), "FRR_test": float(p[te].mean()),
            "false_rejected_test": int(p[te].sum())}


report["B_ablation_reference_checkpoint"] = {
    "stage1_only": row(ood_s1_rej, pos_s1_rej),
    "stage2_vcc_only": row(ood_vcc_rej, pos_vcc_rej),
    "full_cis": row(ood_s1_rej | ood_vcc_rej, pos_s1_rej | pos_vcc_rej),
    "ood_passing_stage1": int((~ood_s1_rej).sum()),
    "vcc_rejects_among_stage1_passed": int((ood_vcc_rej & ~ood_s1_rej).sum()),
    "overlap_both_reject": int((ood_vcc_rej & ood_s1_rej).sum()),
    "test_accuracy": float((pr["pos_cls"][te] == br["pos_label"][pos_idx][te]).mean()),
}

# ---------------------------------------------------------------- C. tuning / held-out separation
TAUS = np.round(np.arange(0.05, 0.651, 0.05), 2)
ood_r, val_r = br["ood_ratio"][keep], pos_ratio[va]
# retention of genuine VALIDATION leaves at the original operating point defines the constraint
val_ret_orig = float((val_r[:, si] >= TAU_ORIG).mean())


def select(tune_idx, min_ret):
    best = None
    for a, s in enumerate(s_grid):
        ret = (val_r[:, a][:, None] >= TAUS[None, :]).mean(0)
        orr = (ood_r[tune_idx, a][:, None] < TAUS[None, :]).mean(0)
        for b, t in enumerate(TAUS):
            if ret[b] + 1e-12 >= min_ret:
                key = (orr[b], ret[b])
                if best is None or key > best[0]:
                    best = (key, s, t)
    return best[1], best[2]


C = {"val_stage1_retention_at_original_point": val_ret_orig, "repeats": 100, "tune_fraction": 0.5}
rng = np.random.default_rng(2026)
held, tuned, fixed_held, chosen = [], [], [], []
for rep in range(100):
    perm = rng.permutation(len(ood_r))
    tu, ho = perm[:len(perm) // 2], perm[len(perm) // 2:]
    s, t = select(tu, val_ret_orig)
    a = s_grid.index(s)
    rej = (ood_r[:, a] < t) | ood_vcc_rej
    tuned.append(rej[tu].mean()); held.append(rej[ho].mean())
    fixed_held.append((ood_s1_rej | ood_vcc_rej)[ho].mean())
    chosen.append((int(s), float(t)))
held, tuned = np.array(held), np.array(tuned)
from collections import Counter
C.update({
    "full_cis_ORR_tuning_half_mean": float(tuned.mean()),
    "full_cis_ORR_heldout_half_mean": float(held.mean()), "heldout_sd": float(held.std(ddof=1)),
    "heldout_p2.5": float(np.percentile(held, 2.5)), "heldout_p97.5": float(np.percentile(held, 97.5)),
    "optimism_gap_mean": float((tuned - held).mean()),
    "fixed_original_thresholds_heldout_mean": float(np.mean(fixed_held)),
    "selected_thresholds_counts": {f"S={k[0]},tau={k[1]}": v for k, v in Counter(chosen).most_common()},
})
report["C_tuning_vs_heldout"] = C

json.dump(report, open(os.path.join(R, "r3_report.json"), "w"), indent=2)
print(json.dumps(report, indent=2))
