"""
Round-3 revision (reviewer 3, point 1): SOURCE-AWARE 5-fold cross-validation.

The 5,932-image benchmark contains flipped/rotated copies of ~321 source photographs, so
image-level random splits leak near-duplicates into the test set. Here every near-duplicate
cluster (source group, pHash Hamming <= 8, see r3_groups.py) is confined to ONE partition.

Fold k: test = bins {2k, 2k+1} (20%), val = bin (2k+2) % 10 (10%), train = remaining 7 bins (70%).
Hyper-parameters identical to the original train_multitask.py.

Per fold we save every prediction (all heads + softmax) for val / test / OOD so that the CIS
ablation, FRR and the max-softmax (MSP) baseline can be computed offline without retraining.

Usage (Kaggle):
  python train_groupkfold.py --rdd_root <Dataset> --end_root <OOD> --folds_csv source_groups_folds.csv \
         --folds 0 1 2 3 4 --w_attr 0.5 --tag mtl
  python train_groupkfold.py ... --w_attr 0 --tag stl        # single-task ResNet-50 baseline
"""
import os, csv, time, json, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mtrnet_model import MTRNet
from dataset import RiceDiseaseDataset, RawImageDataset, build_positive_index, _list_images
from cascade_inference import bio_grey_pass, consistency_score

EPOCHS, LR, BATCH, W_CLS = 50, 1e-4, 32, 1.0
NUM_WORKERS = 4 if os.name != "nt" else 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_splits(rdd_root, folds_csv, k):
    meta = {(r["class_dir"].lower(), r["filename"].lower()): int(r["bin"])
            for r in csv.DictReader(open(folds_csv))}
    test_bins, val_bin = {2 * k, 2 * k + 1}, (2 * k + 2) % 10
    tr, va, te = [], [], []
    for p, c in build_positive_index(rdd_root):
        key = (os.path.basename(os.path.dirname(p)).lower(), os.path.basename(p).lower())
        b = meta[key]
        (te if b in test_bins else va if b == val_bin else tr).append((p, c))
    return tr, va, te


@torch.no_grad()
def predict(model, loader):
    model.eval()
    out = {k: [] for k in ("path", "y", "prob", "shape", "color", "loc")}
    for batch in loader:
        o = model(batch["image"].to(DEVICE))
        out["path"] += list(batch["path"])
        if "diagnosis" in batch:
            out["y"] += batch["diagnosis"].tolist()
        out["prob"].append(torch.softmax(o["diagnosis"], 1).cpu().numpy())
        out["shape"].append(o["shape"].argmax(1).cpu().numpy())
        out["color"].append(o["color"].argmax(1).cpu().numpy())
        out["loc"].append(o["location"].argmax(1).cpu().numpy())
    for k in ("prob", "shape", "color", "loc"):
        out[k] = np.concatenate(out[k])
    out["y"] = np.array(out["y"]); out["path"] = np.array(out["path"])
    return out


def cis_stats(pred):
    cls = pred["prob"].argmax(1)
    s1 = np.array([not bio_grey_pass(p)[0] for p in pred["path"]])
    s2 = np.array([consistency_score(c, a, b, d) < 3
                   for c, a, b, d in zip(cls, pred["shape"], pred["color"], pred["loc"])])
    return s1, s2


def run(args):
    os.makedirs("results_r3", exist_ok=True)
    ood_paths = _list_images(args.end_root)
    w_attr = args.w_attr
    for k in args.folds:
        set_seed(100 + k)
        tr, va, te = load_splits(args.rdd_root, args.folds_csv, k)
        if args.smoke:
            tr, va, te, ood_paths = tr[::200], va[::100], te[::100], ood_paths[:40]
        print(f"[{args.tag} fold{k}] train {len(tr)} | val {len(va)} | test {len(te)} | OOD {len(ood_paths)}")
        model = MTRNet(pretrained=True).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        ce = nn.CrossEntropyLoss()
        trl = DataLoader(RiceDiseaseDataset(tr, train=True), batch_size=BATCH, shuffle=True,
                         num_workers=NUM_WORKERS, pin_memory=True)
        val_l = DataLoader(RiceDiseaseDataset(va, train=False), batch_size=64, num_workers=NUM_WORKERS)
        best, best_state, log = -1.0, None, []
        t_train = time.time()
        for ep in range(args.epochs):
            model.train(); t0 = time.time(); tot = 0.0
            for b in trl:
                opt.zero_grad()
                o = model(b["image"].to(DEVICE, non_blocking=True))
                loss = W_CLS * ce(o["diagnosis"], b["diagnosis"].to(DEVICE))
                if w_attr > 0:
                    loss = loss + w_attr * (ce(o["shape"], b["shape"].to(DEVICE)) +
                                            ce(o["color"], b["color"].to(DEVICE)) +
                                            ce(o["location"], b["location"].to(DEVICE)))
                loss.backward(); opt.step(); tot += loss.item() * len(b["image"])
            vp = predict(model, val_l)
            vacc = float((vp["prob"].argmax(1) == vp["y"]).mean())
            log.append({"epoch": ep + 1, "loss": tot / len(tr), "val_acc": vacc, "sec": time.time() - t0})
            print(f"  fold{k} ep{ep + 1} loss={tot / len(tr):.4f} val_acc={vacc:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if vacc >= best:
                best = vacc
                best_state = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
        train_sec = time.time() - t_train
        model.load_state_dict(best_state)

        te_p = predict(model, DataLoader(RiceDiseaseDataset(te, train=False), batch_size=64, num_workers=NUM_WORKERS))
        va_p = predict(model, val_l)
        oo_p = predict(model, DataLoader(RawImageDataset(ood_paths), batch_size=64, num_workers=NUM_WORKERS))

        # GPU latency, batch size 1 (network only)
        x = torch.randn(1, 3, 224, 224, device=DEVICE); lat = []
        with torch.no_grad():
            for i in range(60):
                if DEVICE == "cuda": torch.cuda.synchronize()
                t0 = time.perf_counter(); model(x)
                if DEVICE == "cuda": torch.cuda.synchronize()
                if i >= 10: lat.append((time.perf_counter() - t0) * 1000)

        yhat = te_p["prob"].argmax(1); y = te_p["y"]
        cm = np.zeros((4, 4), int)
        for a, b_ in zip(y, yhat): cm[a, b_] += 1
        f1s = []
        for c in range(4):
            tp = cm[c, c]; p = tp / max(cm[:, c].sum(), 1); r = tp / max(cm[c].sum(), 1)
            f1s.append(0 if p + r == 0 else 2 * p * r / (p + r))
        o1, o2 = cis_stats(oo_p); p1, p2 = cis_stats(te_p)
        res = {"tag": args.tag, "fold": k, "w_attr": w_attr, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
               "best_val_acc": best, "test_acc": float((yhat == y).mean()), "macro_f1": float(np.mean(f1s)),
               "confusion": cm.tolist(),
               "ORR_stage1_only": float(o1.mean()), "ORR_vcc_only": float(o2.mean()), "ORR_full": float((o1 | o2).mean()),
               "FRR_stage1_only": float(p1.mean()), "FRR_vcc_only": float(p2.mean()), "FRR_full": float((p1 | p2).mean()),
               "attr_consistency_test": float(1 - p2.mean()),
               "train_minutes": train_sec / 60, "gpu_ms_bs1": float(np.mean(lat)),
               "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu"}
        print("RESULT:", json.dumps(res))
        json.dump({"result": res, "log": log}, open(f"results_r3/{args.tag}_fold{k}.json", "w"), indent=1)
        np.savez_compressed(f"results_r3/{args.tag}_fold{k}_preds.npz",
                            **{f"{s}_{n}": v for s, d in (("test", te_p), ("val", va_p), ("ood", oo_p)) for n, v in d.items()})
        if args.save_ckpt:
            torch.save(best_state, f"results_r3/{args.tag}_fold{k}.pt")
        del model, opt; torch.cuda.empty_cache() if DEVICE == "cuda" else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdd_root", required=True)
    ap.add_argument("--end_root", required=True)
    ap.add_argument("--folds_csv", default="source_groups_folds.csv")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--w_attr", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--tag", default="mtl")
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, pipeline check only")
    run(ap.parse_args())
