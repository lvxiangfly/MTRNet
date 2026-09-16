"""Pixel-level verification of pHash near-duplicate matches (test -> train) + visual montage."""
import os, json, numpy as np, cv2
R = os.path.join(os.path.dirname(__file__), "results", "r3")
ph = np.load(os.path.join(R, "phash.npz")); P, S, H, L = ph["paths"], ph["split"], ph["hash"], ph["label"]
POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def pc(x):
    c = np.zeros(x.shape, np.uint8)
    for sh in range(0, 64, 8): c += POP8[((x >> np.uint64(sh)) & np.uint64(255)).astype(np.uint8)]
    return c
def gray(p, k=0, flip=False):
    g = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY); g = cv2.resize(g, (128, 128)).astype(np.float32)
    return g
def variant(g, v):  # same ordering as extraction: rot90 k, then (identity, fliplr)
    r = np.rot90(g, v // 2); return np.fliplr(r) if v % 2 else r
tr = np.where(S == "train")[0]
out = {}
rng = np.random.default_rng(0)
montage = []
for sp in ("test", "val"):
    idx = np.where(S == sp)[0]; corr = []; same_label = 0; rand_corr = []
    for i in idx:
        d = pc(H[tr] ^ H[i, 0]); j, v = np.unravel_index(d.argmin(), d.shape)
        # hash of variant v of train image matched the query => query ~ variant v of train image
        q = gray(P[i]); t = variant(gray(P[tr[j]]), v)
        c = np.corrcoef(q.ravel(), t.ravel())[0, 1]; corr.append(c)
        same_label += int(L[i] == L[tr[j]])
        k = tr[rng.integers(len(tr))]; rand_corr.append(np.corrcoef(q.ravel(), gray(P[k]).ravel())[0, 1])
        if sp == "test" and len(montage) < 8 and rng.random() < 0.03:
            a = cv2.resize(cv2.imread(P[i]), (200, 200)); b = cv2.resize(cv2.imread(P[tr[j]]), (200, 200))
            montage.append(np.hstack([a, np.full((200, 6, 3), 255, np.uint8), b])); print(sp, os.path.basename(P[i]), "<->", os.path.basename(P[tr[j]]), "variant", v, "r=%.3f" % c)
    corr = np.array(corr)
    out[sp] = {"n": int(len(idx)), "match_same_class": same_label, "pixel_corr_median": float(np.median(corr)),
               "pixel_corr>=0.95": int((corr >= .95).sum()), "pixel_corr>=0.90": int((corr >= .90).sum()),
               "random_pair_corr_median": float(np.median(rand_corr))}
rows = [np.hstack(montage[k:k + 2]) for k in range(0, len(montage) - 1, 2)]
cv2.imencode(".png", np.vstack(rows))[1].tofile(os.path.join(R, "dup_montage.png"))
# identical-index check across augmentation groups, e.g. BLAST1_001 vs BLAST2_001
json.dump(out, open(os.path.join(R, "dup_verify.json"), "w"), indent=2); print(json.dumps(out, indent=2))
