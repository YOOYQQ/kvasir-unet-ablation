"""
Grid of the validation images whose ground truth has more than one lesion,
with each ground-truth lesion outlined in its own colour and its size in pixels.
Use it to check that these are really separate polyps, not one polyp whose mask broke apart.

Usage (from D:\\unet_project):
    python lesion/show_multi_lesion.py
Output: results/multi_lesion_check.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "data" / "Kvasir-SEG" / "images"
GT_DIR = Path(r"D:/nnUNet/nnUNet_raw/Dataset501_KvasirSEG/labelsTr")
PER_IMAGE_CSV = ROOT / "results" / "lesion_level_per_image.csv"
OUT = ROOT / "results" / "multi_lesion_check.png"
COLORS = ["lime", "cyan", "yellow", "magenta", "orange"]
STRUCTURE = np.ones((3, 3), dtype=int)

with open(PER_IMAGE_CSV, encoding="utf-8") as f:
    cases = [r["image"] for r in csv.DictReader(f)
             if r["model"] == "nnunet" and int(r["n_gt_lesions"]) > 1]
print(f"{len(cases)} images with more than one lesion")

cols = 4
rows = int(np.ceil(len(cases) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.3 * rows))
axes = np.atleast_1d(axes).ravel()

for ax, case in zip(axes, cases):
    img_path = next(IMG_DIR.glob(f"{case}.*"))
    img = Image.open(img_path).convert("RGB").resize((256, 256), Image.BILINEAR)
    gt = (np.array(Image.open(GT_DIR / f"{case}.png")) > 0).astype(np.uint8)
    lab, n = ndimage.label(gt, structure=STRUCTURE)
    sizes = ndimage.sum(gt, lab, index=range(1, n + 1))

    ax.imshow(img)
    for k in range(1, n + 1):
        ax.contour(lab == k, levels=[0.5], colors=COLORS[(k - 1) % len(COLORS)], linewidths=1.8)
    ax.set_title(f"{case[:12]}...\n{n} lesions: " + ", ".join(str(int(s)) for s in sizes) + " px", fontsize=9)
    ax.axis("off")

for ax in axes[len(cases):]:
    ax.axis("off")

plt.tight_layout()
plt.savefig(OUT, dpi=110)
print(f"Saved: {OUT}")
