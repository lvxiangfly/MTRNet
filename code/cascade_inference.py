"""
Cascade Inference System (CIS) -- EXACT mirror of the original test_with_vcc.py.

Stage I  Bio-Grey Filter : cv2 BGR -> HSV, mask=(H in [12,65]) & (S>60) & (V>40),
                           ratio = plant_px / total_px, PASS if ratio >= TAU_ENV.
                           (image is downscaled if width>640, exactly as original.)
Stage II VCC             : predict (cls,shape,color,loc); consistency score CS is
                           the number of attributes matching EXPERT_RULES[cls];
                           REJECT if CS < 3.  (No confidence threshold -- matches
                           the paper's attribute-consistency logic.)

Metrics:
  * ORR (OOD Rejection Rate) on negative samples   -> reviewer point 2/3
  * FRR (False Rejection Rate) on positive test set -> reviewer point 4
"""
import numpy as np
import cv2
import torch
from PIL import Image
from torch.utils.data import DataLoader

from expert_matrix import expected_attrs
from dataset import RawImageDataset, RiceDiseaseDataset

# ---- Bio-Grey thresholds (IDENTICAL to original test_with_vcc.py) ----------
BEST_H_MIN = 12
BEST_H_MAX = 65
S_THRESHOLD = 60      # S > 60
V_THRESHOLD = 40      # V > 40
TAU_ENV = 0.35        # pass as plant if plant-pixel ratio >= TAU_ENV
CS_MIN = 3            # Stage II: reject if consistency score < 3
# ---------------------------------------------------------------------------


def bio_grey_pass(img_path):
    """Stage I. Returns (passed, ratio). passed=False => rejected as Non-Plant."""
    try:
        img = cv2.imread(img_path)
        if img is None:
            return False, 0.0
        h, w = img.shape[:2]
        if w > 640:                       # speed-up downscale, as in the original
            s = 640 / w
            img = cv2.resize(img, (0, 0), fx=s, fy=s)
            h, w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        mask = (H >= BEST_H_MIN) & (H <= BEST_H_MAX) & (S > S_THRESHOLD) & (V > V_THRESHOLD)
        ratio = np.count_nonzero(mask) / (h * w)
        return (ratio >= TAU_ENV), float(ratio)
    except Exception:
        return False, 0.0


def consistency_score(pred_class, pred_shape, pred_color, pred_location):
    """CS in {0,1,2,3}: number of attributes matching the expert row."""
    es, ec, el = expected_attrs(int(pred_class))
    return int(pred_shape == es) + int(pred_color == ec) + int(pred_location == el)


def cis_reject(img_path, pred_class, pred_shape, pred_color, pred_location):
    """Full cascade. Returns (rejected, stage) with stage in {stage1,stage2,accept}."""
    passed1, _ = bio_grey_pass(img_path)
    if not passed1:
        return True, "stage1"
    cs = consistency_score(pred_class, pred_shape, pred_color, pred_location)
    if cs < CS_MIN:
        return True, "stage2"
    return False, "accept"


# ==========================================================================
@torch.no_grad()
def _predict_batch(model, images, device):
    out = model(images.to(device))
    return {
        "class": out["diagnosis"].argmax(1).cpu().numpy(),
        "shape": out["shape"].argmax(1).cpu().numpy(),
        "color": out["color"].argmax(1).cpu().numpy(),
        "location": out["location"].argmax(1).cpu().numpy(),
    }


def evaluate_ORR(model, ood_paths, device, batch_size=32, num_workers=2):
    """OOD Rejection Rate on negative samples."""
    model.eval()
    dl = DataLoader(RawImageDataset(ood_paths), batch_size=batch_size, num_workers=num_workers)
    n = rej = s1 = s2 = 0
    for batch in dl:
        pred = _predict_batch(model, batch["image"], device)
        for j, path in enumerate(batch["path"]):
            rejected, stage = cis_reject(path, pred["class"][j], pred["shape"][j],
                                         pred["color"][j], pred["location"][j])
            n += 1
            if rejected:
                rej += 1; s1 += (stage == "stage1"); s2 += (stage == "stage2")
    return {"n": n, "rejected": rej, "ORR": rej / n if n else 0.0, "stage1": s1, "stage2": s2}


def evaluate_FRR(model, pos_test_samples, device, batch_size=32, num_workers=2):
    """False Rejection Rate on the POSITIVE test set (genuine leaves wrongly rejected)."""
    model.eval()
    dl = DataLoader(RiceDiseaseDataset(pos_test_samples, train=False),
                    batch_size=batch_size, num_workers=num_workers)
    n = fr = s1 = s2 = 0
    for batch in dl:
        pred = _predict_batch(model, batch["image"], device)
        for j, path in enumerate(batch["path"]):
            rejected, stage = cis_reject(path, pred["class"][j], pred["shape"][j],
                                         pred["color"][j], pred["location"][j])
            n += 1
            if rejected:
                fr += 1; s1 += (stage == "stage1"); s2 += (stage == "stage2")
    return {"n": n, "false_rejected": fr, "FRR": fr / n if n else 0.0, "stage1": s1, "stage2": s2}
