"""Build source groups (near-duplicate clusters) for source-aware splitting."""
import os, re, json, numpy as np, csv
R = os.path.join(os.path.dirname(__file__), "results", "r3")
ph = np.load(os.path.join(R, "phash.npz")); P, H, L = ph["paths"], ph["hash"], ph["label"]
POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def pc(x):
    c = np.zeros(x.shape, np.uint8)
    for sh in range(0, 64, 8): c += POP8[((x >> np.uint64(sh)) & np.uint64(255)).astype(np.uint8)]
    return c
n = len(P); D = np.empty((n, n), np.uint8)
for i in range(n): D[i] = pc(H ^ H[i, 0]).min(1)
D = np.minimum(D, D.T)
def clusters(th):
    parent = np.arange(n)
    def f(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    ii, jj = np.where(np.triu(D <= th, 1))
    for a, b in zip(ii, jj):
        ra, rb = f(a), f(b)
        if ra != rb: parent[rb] = ra
    return np.unique([f(i) for i in range(n)], return_inverse=True)[1]
res = {}
for th in (4, 8, 12):
    g = clusters(th)
    mixed = sum(len(set(L[g == k])) > 1 for k in range(g.max() + 1))
    per_cls = {int(c): int(len(np.unique(g[L == c]))) for c in range(4)}
    sizes = np.bincount(g)
    res[th] = {"groups": int(g.max() + 1), "mixed_class_groups": int(mixed), "groups_per_class": per_cls,
               "size_median": float(np.median(sizes)), "size_max": int(sizes.max())}
    if th == 8: G8 = g
# filename-index hypothesis: e.g. BLAST1_047 & BLAST2_047 share a source
idx_key = [f"{L[i]}_{int(re.findall(r'(\d+)\.[A-Za-z]+$', os.path.basename(p))[0])}" for i, p in enumerate(P)]
res["filename_index_groups"] = len(set(idx_key))
# Distribution of nearest-neighbour distance across ALL other images (dup structure), pixel sanity
nn = np.where(np.eye(n, dtype=bool), 255, D).min(1)
res["images_with_nn_hamming<=4"] = int((nn <= 4).sum())
with open(os.path.join(R, "groups_h8.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["relpath", "label", "group"])
    for p, l, g in zip(P, L, G8):
        w.writerow([os.path.relpath(p, r"D:\Rice_Disease_Project\Final_Dataset").replace("\\", "/"), int(l), int(g)])
json.dump(res, open(os.path.join(R, "groups.json"), "w"), indent=2); print(json.dumps(res, indent=2))
