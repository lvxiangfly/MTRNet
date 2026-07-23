"""
Regenerate Fig 8 (Grad-CAM of the Location branch) at 300 DPI for publication.

Uses the SAME representative image per class as the previously embedded figure
(reproduces gradcam_location.py's random.seed(0) picking sequence), but renders
each panel at high resolution. Outputs:
    results/S1_Fig_GradCAM.png   (overwrites; 300-DPI, re-embedded into the docx)
    results/Fig8.tif             (300-DPI TIFF for PLOS figure upload)
"""
import os, random
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageFont

from mtrnet_model import MTRNet
from dataset import build_positive_index, EVAL_TF
from expert_matrix import DISEASES
from gradcam_location import GradCAM

CKPT = r"D:\Rice_Disease_Project\multitask_best_model.pth"
RDD = r"D:\Rice_Disease_Project\Final_Dataset"
IMGSZ = 600          # per-panel display resolution
LABEL_W = 320
HEADER_H = 64
GAP = 10
DEVICE = "cpu"

FONT = r"C:\Windows\Fonts\arial.ttf"
DISPLAY_NAMES = ["Rice Leaf Blast", "Brown Spot", "Bacterial Leaf Blight", "Tungro"]


def overlay(pil_img, cam):
    base = np.array(pil_img.resize((IMGSZ, IMGSZ)))[:, :, ::-1]   # RGB->BGR
    cam_r = cv2.resize(cam, (IMGSZ, IMGSZ))
    heat = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)
    out = cv2.addWeighted(base, 0.55, heat, 0.45, 0)
    return out[:, :, ::-1]                                        # BGR->RGB


def main():
    model = MTRNet(pretrained=False).to(DEVICE).eval()
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE), strict=False)
    cam_engine = GradCAM(model, model.gradcam_target_layer)

    all_pos = build_positive_index(RDD)
    by_cls = {i: [p for p, c in all_pos if c == i] for i in range(len(DISEASES))}
    # Reproduce EXACTLY gradcam_location.py's picking so images match the embedded fig
    random.seed(0)
    first_pick = {}
    for ci in range(len(DISEASES)):
        picks = random.sample(by_cls[ci], min(3, len(by_cls[ci])))
        first_pick[ci] = picks[0]

    rows = []
    for ci in range(len(DISEASES)):
        pil = Image.open(first_pick[ci]).convert("RGB")
        x = EVAL_TF(pil).unsqueeze(0).to(DEVICE).requires_grad_(True)
        cam_loc = cam_engine(x, head="location")
        x2 = EVAL_TF(pil).unsqueeze(0).to(DEVICE).requires_grad_(True)
        cam_dx = cam_engine(x2, head="diagnosis")
        orig = np.array(pil.resize((IMGSZ, IMGSZ)))
        row = np.concatenate([
            orig,
            255 * np.ones((IMGSZ, GAP, 3), np.uint8),
            overlay(pil, cam_loc),
            255 * np.ones((IMGSZ, GAP, 3), np.uint8),
            overlay(pil, cam_dx),
        ], axis=1)
        rows.append(row)

    panel_w = rows[0].shape[1]
    W = LABEL_W + panel_w
    H = HEADER_H + len(rows) * IMGSZ + (len(rows) - 1) * GAP
    canvas = np.full((H, W, 3), 255, np.uint8)
    y = HEADER_H
    for row in rows:
        canvas[y:y + IMGSZ, LABEL_W:LABEL_W + panel_w] = row
        y += IMGSZ + GAP

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    f_lab = ImageFont.truetype(FONT, 30)
    f_hdr = ImageFont.truetype(FONT, 30)
    # column headers
    for k, txt in enumerate(["Original", "Grad-CAM (Location)", "Grad-CAM (Diagnosis)"]):
        cx = LABEL_W + k * (IMGSZ + GAP) + IMGSZ // 2
        w = draw.textlength(txt, font=f_hdr)
        draw.text((cx - w / 2, 18), txt, fill=(0, 0, 0), font=f_hdr)
    # row labels (wrapped)
    for i, name in enumerate(DISPLAY_NAMES):
        cy = HEADER_H + i * (IMGSZ + GAP) + IMGSZ // 2
        words = name.split()
        lines = [words[0]] if len(words) == 1 else [" ".join(words[:-1]), words[-1]]
        for j, ln in enumerate(lines):
            draw.text((16, cy - 16 + j * 34), ln, fill=(0, 0, 0), font=f_lab)

    os.makedirs("results", exist_ok=True)
    img.save("results/S1_Fig_GradCAM.png", dpi=(300, 300))
    img.save("results/Fig8.tif", dpi=(300, 300), compression="tiff_lzw")
    print(f"saved results/S1_Fig_GradCAM.png and results/Fig8.tif  ({W}x{H}px, ~{W/300:.1f}x{H/300:.1f} in @300dpi)")


if __name__ == "__main__":
    main()
