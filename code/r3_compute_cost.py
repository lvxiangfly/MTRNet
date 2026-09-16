"""
Round-3 revision: computational cost of MTRNet + CIS (editor point 3 / reviewer 4).
Params, FLOPs (torch FlopCounterMode, 224x224), CPU latency of Stage I and the network.
"""
import os, sys, time, json, platform
import numpy as np
import cv2
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(__file__))
from mtrnet_model import MTRNet
from dataset import _list_images

ROOT = r"D:\Rice_Disease_Project"
OUT = os.path.join(os.path.dirname(__file__), "results", "r3")

model = MTRNet(pretrained=False)
model.load_state_dict(torch.load(os.path.join(ROOT, "multitask_best_model.pth"), map_location="cpu"), strict=False)
model.eval()

total = sum(p.numel() for p in model.parameters())
heads = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("backbone"))
x = torch.randn(1, 3, 224, 224)
with FlopCounterMode(display=False) as fc, torch.no_grad():
    model(x)
flops = fc.get_total_flops()  # FlopCounterMode counts FLOPs (~2x MACs)


def bench(fn, n=100, warm=10):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); t.append(time.perf_counter() - t0)
    return float(np.mean(t) * 1000), float(np.std(t) * 1000)


res = {"cpu": platform.processor(), "torch": torch.__version__,
       "params_total_M": total / 1e6, "params_heads_M": heads / 1e6,
       "GFLOPs": flops / 1e9, "GMACs": flops / 2e9}

for th in (1, 16):
    torch.set_num_threads(th)
    with torch.no_grad():
        res[f"net_ms_bs1_threads{th}"] = bench(lambda: model(x))

imgs = [cv2.imread(p) for p in _list_images(os.path.join(ROOT, "Final_Dataset", "test"))[:200]]


def stage1(img):
    h, w = img.shape[:2]
    if w > 640:
        s = 640 / w
        img = cv2.resize(img, (0, 0), fx=s, fy=s)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 12) & (hsv[..., 0] <= 65) & (hsv[..., 1] > 60) & (hsv[..., 2] > 40)
    return np.count_nonzero(m) / m.size >= 0.35


it = iter(range(10 ** 9))
res["stage1_ms_per_image"] = bench(lambda: stage1(imgs[next(it) % len(imgs)]), n=200)
res["checkpoint_MB"] = os.path.getsize(os.path.join(ROOT, "multitask_best_model.pth")) / 2 ** 20
json.dump(res, open(os.path.join(OUT, "compute_cost.json"), "w"), indent=2)
print(json.dumps(res, indent=2))
