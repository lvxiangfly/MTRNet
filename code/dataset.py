"""
Dataset utilities for MTRNet revision experiments.

Expects an ImageFolder-style layout where each disease class is a subfolder:

      *.jpg

    END_ROOT/                 (1,000 OOD negative images, any subfolder layout)
        *.jpg / animals/... / etc.

Attribute labels (shape/color/location) are generated on-the-fly from the class
label via the Expert Knowledge Matrix (weak supervision).

>>> TODO(user): set RDD_ROOT / END_ROOT below, or pass them in from the scripts.
"""
import os
from glob import glob

from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

from expert_matrix import DISEASES, DISEASE2IDX, attr_labels_from_class

IMG_SIZE = 224

# Matches the ORIGINAL train_multitask.py transforms exactly.
TRAIN_TF = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.1, contrast=0.1),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

EVAL_TF = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

IMG_EXT = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.JPEG", "*.PNG")

# Maps the on-disk class folder names to the canonical disease names in Table 1.
# The dataset ships with folders 0_Blast / 1_BrownSpot / 2_Blight / 3_Tungro.
FOLDER_MAP = {
    "0_Blast":      "Leaf Blast",
    "1_BrownSpot":  "Brown Spot",
    "2_Blight":     "Bacterial Leaf Blight",
    "3_Tungro":     "Tungro",
}
SPLIT_DIRS = ("train", "val", "test")


def _list_images(folder):
    files = set()  # set() dedupes the *.jpg vs *.JPG double-count on case-insensitive FS
    for ext in IMG_EXT:
        files.update(glob(os.path.join(folder, "**", ext), recursive=True))
    return sorted(files)


def _class_dirs_for(root):
    """Yield (class_folder_dir, canonical_name). Auto-handles both a flat root and
    a train/val/test pre-split root (pooling all splits back together)."""
    # Case A: root directly contains the class folders
    if any(os.path.isdir(os.path.join(root, f)) for f in FOLDER_MAP):
        for folder, canon in FOLDER_MAP.items():
            d = os.path.join(root, folder)
            if os.path.isdir(d):
                yield d, canon
        return
    # Case B: root contains train/val/test, each with the class folders -> pool them
    found = False
    for split in SPLIT_DIRS:
        sp = os.path.join(root, split)
        if not os.path.isdir(sp):
            continue
        for folder, canon in FOLDER_MAP.items():
            d = os.path.join(sp, folder)
            if os.path.isdir(d):
                found = True
                yield d, canon
    if not found:
        raise FileNotFoundError(
            f"No class folders found under {root}. Expected either "
            f"{list(FOLDER_MAP)} directly, or under train/val/test.")


def build_positive_index(rdd_root):
    """Return list of (path, class_idx) for ALL positive images, pooled across any
    train/val/test split so that multi-seed / k-fold can re-partition them."""
    samples = []
    for cls_dir, canon in _class_dirs_for(rdd_root):
        idx = DISEASE2IDX[canon]
        for p in _list_images(cls_dir):
            samples.append((p, idx))
    if not samples:
        raise FileNotFoundError(f"No images found under {rdd_root}")
    return samples


class RiceDiseaseDataset(Dataset):
    """Positive samples with class + auto-generated attribute labels."""
    def __init__(self, samples, train=False):
        self.samples = samples
        self.tf = TRAIN_TF if train else EVAL_TF

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, cls = self.samples[i]
        img = Image.open(path).convert("RGB")
        x = self.tf(img)
        s, c, l = attr_labels_from_class(cls)
        return {
            "image": x,
            "path": path,
            "diagnosis": cls,
            "shape": s, "color": c, "location": l,
        }


class RawImageDataset(Dataset):
    """OOD / raw images returned as (PIL for HSV filtering, tensor for the net)."""
    def __init__(self, paths):
        self.paths = paths
        self.tf = EVAL_TF

    @classmethod
    def from_folder(cls, root):
        return cls(_list_images(root))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = self.paths[i]
        img = Image.open(path).convert("RGB")
        return {"path": path, "image": self.tf(img)}
