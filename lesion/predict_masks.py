"""
Save U-Net predicted masks for the 200 validation images.

Output: one PNG per image, named like nnU-Net's predictions ({case}.png),
256x256, values 0 (background) and 1 (polyp).
Note: 0/1 masks look completely black in an image viewer. That is expected.

Usage (from D:\\unet_project, with the U-Net environment active):
    python lesion/predict_masks.py
    python lesion/predict_masks.py --runs aug_seed42
    python lesion/predict_masks.py --runs aug_seed42 --ckpt-name best.pth
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from unet import UNet  # noqa: E402
from train import SegmentationDataset, IMG_DIR, MASK_DIR, SPLIT_PATH  # noqa: E402

RUNS_DIR = ROOT / "runs"
OUT_ROOT = ROOT / "results" / "preds_unet"


def dice_iou_np(pred, gt, eps=1e-7):
    inter = float((pred * gt).sum())
    union = float(pred.sum() + gt.sum())
    dice = (2 * inter + eps) / (union + eps)
    iou = (inter + eps) / (union - inter + eps)
    return dice, iou


@torch.no_grad()
def predict_run(run_name, ckpt_name, val_filenames, device):
    ckpt = RUNS_DIR / run_name / ckpt_name
    assert ckpt.exists(), f"Checkpoint not found: {ckpt}"

    model = UNet(in_channels=3, out_classes=1).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    out_dir = OUT_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Same preprocessing as validation during training (resize to 256, no augmentation)
    dataset = SegmentationDataset(IMG_DIR, MASK_DIR, val_filenames, img_size=(256, 256), augment=False)

    dices, ious = [], []
    for idx, fname in enumerate(val_filenames):
        img_tensor, mask_tensor = dataset[idx]
        logits = model(img_tensor.unsqueeze(0).to(device))
        pred = (logits > 0.0).squeeze().cpu().numpy().astype(np.uint8)  # 0/1, shape 256x256
        gt = mask_tensor.squeeze().numpy().astype(np.uint8)

        case = Path(fname).stem
        Image.fromarray(pred).save(out_dir / f"{case}.png")

        d, i = dice_iou_np(pred, gt)
        dices.append(d)
        ious.append(i)

    n_saved = len(list(out_dir.glob("*.png")))
    print(f"{run_name}: saved {n_saved} masks to {out_dir}")
    print(f"  sanity check -> mean Dice {np.mean(dices):.4f}, mean IoU {np.mean(ious):.4f}")
    return float(np.mean(dices))


def main():
    parser = argparse.ArgumentParser(description="Save U-Net validation masks for lesion-level evaluation")
    parser.add_argument("--runs", nargs="+", default=["aug_seed42", "aug_seed43", "aug_seed44"],
                        help="Run folders inside runs/ (default: the three augmented seeds)")
    parser.add_argument("--ckpt-name", default="last.pth",
                        help="last.pth = final epoch (what the README reports); best.pth = best epoch")
    args = parser.parse_args()

    assert SPLIT_PATH.exists(), f"Split file not found: {SPLIT_PATH}"
    val_filenames = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["val"]
    assert len(val_filenames) == 200, f"Expected 200 validation images, found {len(val_filenames)}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    for run_name in args.runs:
        predict_run(run_name, args.ckpt_name, val_filenames, device)


if __name__ == "__main__":
    main()
