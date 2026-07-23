"""
Grad-CAM for the Location Head (reviewer point 5).

Generates spatial activation maps w.r.t. the LOCATION branch to visually test
whether the branch responds to genuine onset regions (leaf tip/margin vs. whole
leaf) rather than image-layout shortcuts. NO retraining required.

Produces one panel per class into results/gradcam/.

Usage:
    python gradcam_location.py --ckpt results/mtrnet_seed0.pt --rdd_root ./RDD \
        --per_class 3

Recommended figure for the paper: a grid with rows = 4 diseases, columns =
[original | Grad-CAM(Location) | Grad-CAM(Diagnosis)], so the reviewer can see
the location branch concentrating on margins for Bacterial Leaf Blight and
diffusing for whole-leaf diseases.
"""
import os, argparse, random
import numpy as np
import cv2
import torch
import torch.nn.functional as F

from mtrnet_model import MTRNet
from dataset import build_positive_index, EVAL_TF
from expert_matrix import DISEASES
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.acts = None
        self.grads = None
        target_layer.register_forward_hook(self._fwd)
        target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, m, i, o): self.acts = o.detach()
    def _bwd(self, m, gi, go): self.grads = go[0].detach()

    def __call__(self, x, head, class_idx=None):
        self.model.zero_grad()
        out = self.model(x)
        logits = out[head]
        if class_idx is None:
            class_idx = logits.argmax(1).item()
        logits[0, class_idx].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)   # GAP over gradients
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def overlay(pil_img, cam):
    img = np.array(pil_img.resize((224, 224)))[:, :, ::-1]  # RGB->BGR
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.55, heat, 0.45, 0)


def main(args):
    os.makedirs("results/gradcam", exist_ok=True)
    model = MTRNet(pretrained=False).to(DEVICE).eval()
    model.load_state_dict(torch.load(args.ckpt, map_location=DEVICE), strict=False)
    cam_engine = GradCAM(model, model.gradcam_target_layer)

    all_pos = build_positive_index(args.rdd_root)
    by_cls = {i: [p for p, c in all_pos if c == i] for i in range(len(DISEASES))}
    random.seed(0)

    for ci, disease in enumerate(DISEASES):
        picks = random.sample(by_cls[ci], min(args.per_class, len(by_cls[ci])))
        for k, path in enumerate(picks):
            pil = Image.open(path).convert("RGB")
            x = EVAL_TF(pil).unsqueeze(0).to(DEVICE).requires_grad_(True)
            cam_loc = cam_engine(x, head="location")
            x2 = EVAL_TF(pil).unsqueeze(0).to(DEVICE).requires_grad_(True)
            cam_dx = cam_engine(x2, head="diagnosis")
            row = np.hstack([
                np.array(pil.resize((224, 224)))[:, :, ::-1],
                overlay(pil, cam_loc),
                overlay(pil, cam_dx),
            ])
            fn = f"results/gradcam/{disease.replace(' ', '_')}_{k}.png"
            cv2.imwrite(fn, row)
            print("saved", fn)
    print("\nColumns per panel: [original | Grad-CAM(Location) | Grad-CAM(Diagnosis)]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="multitask_best_model.pth")
    ap.add_argument("--rdd_root", default="./Dataset")
    ap.add_argument("--per_class", type=int, default=3)
    main(ap.parse_args())
