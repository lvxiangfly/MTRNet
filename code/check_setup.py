"""
Preflight check. Run this FIRST, before any training.
Verifies: dependencies, GPU, data layout & counts, thresholds, and that the
model does a forward pass. Fixes here are cheap; failures mid-training are not.

Usage:
    python check_setup.py --rdd_root ./RDD --end_root ./END
"""
import argparse, sys, os


def ok(m):   print("  [OK]   " + m)
def bad(m):  print("  [FAIL] " + m)
def warn(m): print("  [WARN] " + m)


def main(args):
    problems = 0

    print("\n1) Dependencies")
    for mod in ["torch", "torchvision", "cv2", "sklearn", "scipy", "PIL", "numpy"]:
        try:
            __import__(mod); ok(mod)
        except Exception as e:
            bad(f"{mod} missing -> pip install it ({e})"); problems += 1

    print("\n2) GPU")
    try:
        import torch
        if torch.cuda.is_available():
            ok(f"CUDA available: {torch.cuda.get_device_name(0)}")
            free = torch.cuda.mem_get_info()[0] / 1e9
            (ok if free > 3 else warn)(f"~{free:.1f} GB free VRAM (batch=32 needs ~6-8GB; lower --batch if OOM)")
        else:
            warn("No CUDA GPU -> will run on CPU (5x training will be VERY slow)")
    except Exception as e:
        bad(str(e)); problems += 1

    print("\n3) Data layout (positive / RDD)")
    from expert_matrix import DISEASES
    from dataset import build_positive_index, _list_images
    total = 0
    if not os.path.isdir(args.rdd_root):
        bad(f"RDD root not found: {args.rdd_root}"); problems += 1
    else:
        try:
            samples = build_positive_index(args.rdd_root)
            per_cls = {d: 0 for d in DISEASES}
            for _, ci in samples:
                per_cls[DISEASES[ci]] += 1
            for d, n in per_cls.items():
                (ok if n > 0 else bad)(f"{d}: {n} images")
                if n == 0: problems += 1
            total = len(samples)
            ok(f"Total positive images (pooled across splits): {total}  (paper reports 5932)")
            if total != 5932:
                warn("Count != 5932 -> make sure this is the same dataset as the paper")
        except Exception as e:
            bad(f"could not index RDD: {e}"); problems += 1

    print("\n4) Data layout (OOD / END)")
    if not os.path.isdir(args.end_root):
        bad(f"END root not found: {args.end_root}"); problems += 1
    else:
        n = len(_list_images(args.end_root))
        (ok if n > 0 else bad)(f"OOD images: {n}  (paper reports 1000)")
        if n == 0: problems += 1

    print("\n5) Bio-Grey thresholds (should match the original test_with_vcc.py)")
    import cascade_inference as C
    warn(f"H in [{C.BEST_H_MIN},{C.BEST_H_MAX}]  S>{C.S_THRESHOLD}  V>{C.V_THRESHOLD}  "
         f"TAU_ENV={C.TAU_ENV}  CS_MIN={C.CS_MIN}")
    warn("^ These are pre-filled from your project; change only if your paper differs.")

    print("\n6) Model forward pass")
    try:
        import torch
        from mtrnet_model import MTRNet
        m = MTRNet(pretrained=False)
        out = m(torch.randn(2, 3, 224, 224))
        shapes = {k: tuple(v.shape) for k, v in out.items()}
        ok(f"forward OK, head outputs: {shapes}")
    except Exception as e:
        bad(f"model forward failed: {e}"); problems += 1

    print("\n" + "=" * 50)
    if problems == 0:
        print("ALL CHECKS PASSED. You can start training.")
    else:
        print(f"{problems} problem(s) found. Fix them before training.")
    print("=" * 50)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rdd_root", default="./RDD")
    ap.add_argument("--end_root", default="./END")
    main(ap.parse_args())
