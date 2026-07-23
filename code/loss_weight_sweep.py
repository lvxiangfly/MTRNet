"""
Loss-weight sensitivity sweep for the attribute heads (reviewer point 6).

Justifies W_attr = 0.5 by training under attribute weights {0.25, 0.5, 1.0}
(classification weight fixed at 1.0) and reporting validation accuracy +
attribute consistency. Uses a single fixed seed and the pooled-then-split data,
mirroring train_multiseed.py.

Usage:
    python loss_weight_sweep.py --rdd_root <Dataset> --seed 0
"""
import argparse
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

from dataset import RiceDiseaseDataset, build_positive_index
from expert_matrix import expected_attrs
import train_multiseed as T

DEVICE = T.DEVICE
WEIGHTS = [0.25, 0.5, 1.0]


@torch.no_grad()
def val_metrics(model, samples):
    model.eval()
    dl = DataLoader(RiceDiseaseDataset(samples, train=False), batch_size=32, num_workers=T.NUM_WORKERS)
    y, yh, consistent, total = [], [], 0, 0
    for batch in dl:
        out = model(batch["image"].to(DEVICE))
        cls = out["diagnosis"].argmax(1).cpu()
        sh = out["shape"].argmax(1).cpu(); co = out["color"].argmax(1).cpu(); lo = out["location"].argmax(1).cpu()
        yh += cls.tolist(); y += batch["diagnosis"].tolist()
        for i in range(len(cls)):
            es, ec, el = expected_attrs(int(cls[i]))
            consistent += int(sh[i] == es and co[i] == ec and lo[i] == el)
            total += 1
    return accuracy_score(y, yh), consistent / total


def main(args):
    all_pos = build_positive_index(args.rdd_root)
    paths = [p for p, _ in all_pos]; labels = [c for _, c in all_pos]
    train_s, val_s, _ = T._splits_seed(paths, labels, args.seed)

    print(f"{'W_attr':>8}{'Val Acc':>12}{'Attr Consistency':>20}")
    for w in WEIGHTS:
        # override the three attribute weights (classification stays 1.0)
        T.W_SHAPE = T.W_COLOR = T.W_LOC = w
        model, _ = T.train_one(train_s, val_s, args.seed)
        acc, cons = val_metrics(model, val_s)
        print(f"{w:>8}{acc*100:>11.2f}%{cons*100:>19.2f}%")
    print("\n>>> Report the W_attr=0.5 row as the selected trade-off in the paper.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdd_root", default="./Dataset")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
