"""Assign near-duplicate source groups (pHash<=8 clusters) to 10 class-stratified bins.
Fold k of the 5-fold source-aware CV: test = bins {2k, 2k+1} (20%), val = bin (2k+2)%10 (10%), train = rest (70%)."""
import csv, os, numpy as np, collections
R = os.path.join(os.path.dirname(__file__), "results", "r3")
rows = list(csv.DictReader(open(os.path.join(R, "groups_h8.csv"))))
rng = np.random.default_rng(42)
size = collections.Counter(r["group"] for r in rows)
glabel = {r["group"]: r["label"] for r in rows}
bin_of = {}
for c in sorted(set(glabel.values())):
    gs = [g for g in size if glabel[g] == c]
    rng.shuffle(gs); gs.sort(key=lambda g: -size[g])
    load = np.zeros(10)
    for g in gs:
        b = int(np.argmin(load)); bin_of[g] = b; load[b] += size[g]
    print("class", c, "groups", len(gs), "images/bin", load.astype(int).tolist())
with open(os.path.join(R, "source_groups_folds.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["class_dir", "filename", "label", "group", "bin"])
    for r in rows:
        cd, fn = r["relpath"].split("/")[-2:]
        w.writerow([cd, fn, r["label"], r["group"], bin_of[r["group"]]])
