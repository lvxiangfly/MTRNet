"""
Multi-seed / 5-fold training + evaluation driver (reviewer point 1), mirroring
the ORIGINAL train_multitask.py (same backbone, aug, loss weights, optimizer,
epochs, and best-val-accuracy checkpoint selection).

To answer the reviewer's concern about a "privileged split", all positive images
are POOLED across the original train/val/test folders and RE-PARTITIONED 8:1:1
(stratified) independently for each seed. Each run logs test Accuracy, macro-F1,
ORR, and FRR. Aggregate with aggregate_metrics.py -> Mean +/- SD + 95% CI.

Usage:
    python train_multiseed.py --mode seed  --seeds 0 1 2 3 4 --rdd_root <Dataset> --end_root <OOD>
    python train_multiseed.py --mode kfold --folds 5         --rdd_root <Dataset> --end_root <OOD>
"""
import os, csv, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score

from mtrnet_model import MTRNet
from dataset import RiceDiseaseDataset, build_positive_index, _list_images
from cascade_inference import evaluate_ORR, evaluate_FRR

# ---- Hyper-parameters -- IDENTICAL to the original train_multitask.py --------
EPOCHS = 50
LR = 1e-4
BATCH = 32
W_CLS, W_SHAPE, W_COLOR, W_LOC = 1.0, 0.5, 0.5, 0.5   # Eq.(3)
NUM_WORKERS = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def multitask_loss(out, batch, ce):
    return (W_CLS   * ce(out["diagnosis"], batch["diagnosis"].to(DEVICE)) +
            W_SHAPE * ce(out["shape"],     batch["shape"].to(DEVICE)) +
            W_COLOR * ce(out["color"],     batch["color"].to(DEVICE)) +
            W_LOC   * ce(out["location"],  batch["location"].to(DEVICE)))


@torch.no_grad()
def _cls_preds(model, samples):
    model.eval()
    dl = DataLoader(RiceDiseaseDataset(samples, train=False), batch_size=BATCH, num_workers=NUM_WORKERS)
    y, yh = [], []
    for batch in dl:
        out = model(batch["image"].to(DEVICE))
        yh += out["diagnosis"].argmax(1).cpu().tolist()
        y += batch["diagnosis"].tolist()
    return y, yh


def eval_accuracy(model, samples):
    y, yh = _cls_preds(model, samples)
    return accuracy_score(y, yh)


def eval_test(model, samples):
    y, yh = _cls_preds(model, samples)
    return accuracy_score(y, yh), f1_score(y, yh, average="macro")


def train_one(train_s, val_s, seed):
    set_seed(seed)
    model = MTRNet(pretrained=True).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ce = nn.CrossEntropyLoss()
    tr = DataLoader(RiceDiseaseDataset(train_s, train=True), batch_size=BATCH,
                    shuffle=True, num_workers=NUM_WORKERS)
    best_state, best_val = None, -1.0
    for ep in range(EPOCHS):
        model.train()
        for batch in tr:
            opt.zero_grad()
            loss = multitask_loss(model(batch["image"].to(DEVICE)), batch, ce)
            loss.backward(); opt.step()
        val_acc = eval_accuracy(model, val_s)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  seed{seed} epoch {ep+1}/{EPOCHS}  val_acc={val_acc:.4f}")
    model.load_state_dict(best_state)
    return model, best_val


def _splits_seed(paths, labels, seed):
    tr, tmp, ytr, ytmp = train_test_split(paths, labels, test_size=0.2, stratify=labels, random_state=seed)
    va, te, yva, yte = train_test_split(tmp, ytmp, test_size=0.5, stratify=ytmp, random_state=seed)
    return list(zip(tr, ytr)), list(zip(va, yva)), list(zip(te, yte))


def run(args):
    os.makedirs("results", exist_ok=True)
    all_pos = build_positive_index(args.rdd_root)
    ood_paths = _list_images(args.end_root)
    paths = [p for p, _ in all_pos]; labels = [c for _, c in all_pos]
    print(f"Pooled positives: {len(paths)} | OOD: {len(ood_paths)} | device: {DEVICE}")

    rows = []
    iters = ([("seed", s) for s in args.seeds] if args.mode == "seed"
             else [("fold", k) for k in range(args.folds)])

    if args.mode == "kfold":
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
        folds = list(skf.split(paths, labels))

    for tag, i in iters:
        if args.mode == "seed":
            train_s, val_s, test_s = _splits_seed(paths, labels, i)
            seed = i
        else:
            tr_idx, te_idx = folds[i]
            tr_p = [paths[j] for j in tr_idx]; tr_l = [labels[j] for j in tr_idx]
            trp, vap, trl, val = train_test_split(tr_p, tr_l, test_size=1/9, stratify=tr_l, random_state=42)
            train_s = list(zip(trp, trl)); val_s = list(zip(vap, val))
            test_s = list(zip([paths[j] for j in te_idx], [labels[j] for j in te_idx]))
            seed = 42 + i

        model, best_val = train_one(train_s, val_s, seed)
        acc, f1 = eval_test(model, test_s)
        orr = evaluate_ORR(model, ood_paths, DEVICE, num_workers=NUM_WORKERS)["ORR"]
        frr = evaluate_FRR(model, test_s, DEVICE, num_workers=NUM_WORKERS)["FRR"]
        row = dict(run=f"{tag}{i}", seed=seed, val_acc=round(best_val, 4),
                   test_acc=round(acc, 4), macro_f1=round(f1, 4),
                   ORR=round(orr, 4), FRR=round(frr, 4))
        rows.append(row); print("RESULT:", row)
        torch.save(model.state_dict(), f"results/mtrnet_{tag}{i}.pt")

    with open("results/runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("\nSaved -> results/runs.csv   Next: python aggregate_metrics.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdd_root", default="./Dataset")
    ap.add_argument("--end_root", default="./OOD")
    ap.add_argument("--mode", choices=["seed", "kfold"], default="seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds", type=int, default=5)
    run(ap.parse_args())
