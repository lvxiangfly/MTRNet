"""
Round-3 revision: extract everything needed for the reviewer-3 analyses in one pass.

Outputs (results/r3/):
  phash.npz        dihedral-invariant 64-bit pHashes for all 5,932 positives
  bio_ratios.npz   Stage-I plant-pixel ratios for positives + 1,000 OOD under a grid of S thresholds
  preds.npz        released-checkpoint predictions (cls/shape/color/loc) for OOD + val + test positives
"""
import os, sys, glob
import numpy as np
import cv2
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from mtrnet_model import MTRNet
from dataset import EVAL_TF, FOLDER_MAP, _list_images

ROOT = r"D:\Rice_Disease_Project"
FINAL = os.path.join(ROOT, "Final_Dataset")
NOISE = os.path.join(ROOT, "test_noise")
CKPT = os.path.join(ROOT, "multitask_best_model.pth")
OUT = os.path.join(os.path.dirname(__file__), "results", "r3")
os.makedirs(OUT, exist_ok=True)

H_MIN, H_MAX, V_MIN = 12, 65, 40
S_GRID = [20, 30, 40, 50, 60, 70, 80, 90, 100]
CLASSES = list(FOLDER_MAP)


def positives():
    rows = []
    for split in ("train", "val", "test"):
        for ci, c in enumerate(CLASSES):
            for p in _list_images(os.path.join(FINAL, split, c)):
                rows.append((p, split, ci))
    return rows


def read_bgr(path):
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img


def phash_dihedral(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    hashes = []
    for k in range(4):
        r = np.rot90(g, k)
        for m in (r, np.fliplr(r)):
            d = cv2.dct(np.ascontiguousarray(m))[:8, :8]
            bits = (d > np.median(d)).flatten()
            hashes.append(np.packbits(bits).view(">u8")[0])
    return np.array(hashes, dtype=np.uint64)  # [8]; index 0 = identity


def bio_ratios(img):
    h, w = img.shape[:2]
    if w > 640:
        s = 640 / w
        img = cv2.resize(img, (0, 0), fx=s, fy=s)
        h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    base = (H >= H_MIN) & (H <= H_MAX) & (V > V_MIN)
    return np.array([np.count_nonzero(base & (S > s)) / (h * w) for s in S_GRID])


def load(p):
    try:
        return EVAL_TF(Image.open(p).convert("RGB"))
    except Exception:
        print("  unreadable:", p)
        return torch.zeros(3, 224, 224)


@torch.no_grad()
def predict(model, paths, bs=32):
    outs = {k: [] for k in ("cls", "shape", "color", "loc", "cls_prob")}
    for i in range(0, len(paths), bs):
        x = torch.stack([load(p) for p in paths[i:i + bs]])
        o = model(x)
        outs["cls"].append(o["diagnosis"].argmax(1).numpy())
        outs["cls_prob"].append(torch.softmax(o["diagnosis"], 1).max(1).values.numpy())
        outs["shape"].append(o["shape"].argmax(1).numpy())
        outs["color"].append(o["color"].argmax(1).numpy())
        outs["loc"].append(o["location"].argmax(1).numpy())
        print(f"  pred {i + len(paths[i:i + bs])}/{len(paths)}", flush=True)
    return {k: np.concatenate(v) for k, v in outs.items()}


def main():
    pos = positives()
    ood = _list_images(NOISE)
    print(len(pos), "positives,", len(ood), "OOD")
    ppaths = [r[0] for r in pos]

    hashes, pr = [], []
    for i, p in enumerate(ppaths):
        img = read_bgr(p)
        hashes.append(phash_dihedral(img))
        pr.append(bio_ratios(img))
        if i % 1000 == 0:
            print("  pos", i, flush=True)
    orat = []
    for p in ood:
        img = read_bgr(p)
        orat.append(bio_ratios(img) if img is not None else np.zeros(len(S_GRID)))

    np.savez(os.path.join(OUT, "phash.npz"), paths=np.array(ppaths), split=np.array([r[1] for r in pos]),
             label=np.array([r[2] for r in pos]), hash=np.stack(hashes))
    np.savez(os.path.join(OUT, "bio_ratios.npz"), s_grid=np.array(S_GRID), pos_paths=np.array(ppaths),
             pos_split=np.array([r[1] for r in pos]), pos_label=np.array([r[2] for r in pos]),
             pos_ratio=np.stack(pr), ood_paths=np.array(ood), ood_ratio=np.stack(orat))

    torch.set_num_threads(16)
    model = MTRNet(pretrained=False)
    model.load_state_dict(torch.load(CKPT, map_location="cpu"), strict=False)
    model.eval()
    sel = [i for i, r in enumerate(pos) if r[1] in ("val", "test")]
    pp = predict(model, [ppaths[i] for i in sel])
    po = predict(model, ood)
    np.savez(os.path.join(OUT, "preds.npz"), pos_idx=np.array(sel),
             **{"pos_" + k: v for k, v in pp.items()}, **{"ood_" + k: v for k, v in po.items()})
    print("done")


if __name__ == "__main__":
    main()
