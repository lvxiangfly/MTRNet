"""
FRR (+ ORR sanity check) for a SINGLE checkpoint on a FIXED test set
(reviewer point 4). No retraining.

Typical use -- reproduce the paper's numbers with the released model on the
original fixed test split:

    python run_frr.py --ckpt multitask_best_model.pth \
        --test_dir  ".../Final_Dataset/test" \
        --noise_dir ".../test_noise"

--test_dir must contain the 4 class subfolders (0_Blast/1_BrownSpot/2_Blight/
3_Tungro). ORR is printed too so you can confirm it equals the reported 818/1000.
"""
import argparse
import torch

from mtrnet_model import MTRNet
from dataset import build_positive_index, _list_images
from cascade_inference import evaluate_FRR, evaluate_ORR

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main(args):
    model = MTRNet(pretrained=False).to(DEVICE)
    ckpt = torch.load(args.ckpt, map_location=DEVICE)
    model.load_state_dict(ckpt, strict=False)
    model.eval()

    test_s = build_positive_index(args.test_dir)     # 595 positive test leaves
    frr = evaluate_FRR(model, test_s, DEVICE, num_workers=args.workers)
    print("\n===== False Rejection Rate (positive test set) =====")
    print(f"Positive test images        : {frr['n']}")
    print(f"Falsely rejected by CIS     : {frr['false_rejected']}"
          f"  (Stage I: {frr['stage1']}, Stage II: {frr['stage2']})")
    print(f"FRR                         : {frr['FRR']*100:.2f}%")

    if args.noise_dir:
        orr = evaluate_ORR(model, _list_images(args.noise_dir), DEVICE, num_workers=args.workers)
        print("\n===== OOD Rejection Rate (sanity check vs paper) =====")
        print(f"Negative samples            : {orr['n']}")
        print(f"Rejected                    : {orr['rejected']}"
              f"  (Stage I: {orr['stage1']}, Stage II: {orr['stage2']})")
        print(f"ORR                         : {orr['ORR']*100:.2f}%   (paper: 81.80% = 818/1000)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="multitask_best_model.pth")
    ap.add_argument("--test_dir", required=True, help="positive test set with 4 class subfolders")
    ap.add_argument("--noise_dir", default=None, help="optional: 1000 OOD images for ORR check")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 = safe on Windows)")
    main(ap.parse_args())
