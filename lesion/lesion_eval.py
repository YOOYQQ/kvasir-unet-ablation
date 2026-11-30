"""
Lesion-level evaluation of U-Net (3 seeds) and nnU-Net on the 200 Kvasir-SEG validation images.

Image-level Dice mixes two different errors: missing a polyp and predicting an
extra region somewhere else. This script separates them:
  - each connected region in the ground truth is one lesion (polyp)
  - each connected region in a prediction is one predicted component
  - a lesion is DETECTED if any predicted pixel touches it          (sensitivity_any)
  - a stricter criterion: lesion IoU >= 0.5 with the components that touch it (sensitivity_iou50)
  - a predicted component that touches no lesion is a FALSE POSITIVE (fp_per_image)

Every model is also evaluated with "keep the largest connected component" (LCC)
post-processing, which tests the idea in the README's Next steps without retraining.

Usage (from D:\\unet_project, U-Net environment, after lesion/predict_masks.py):
    python -m pip install scipy
    python lesion/lesion_eval.py
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent

# ---- paths (edit if yours differ) ----
GT_DIR = Path(r"D:/nnUNet/nnUNet_raw/Dataset501_KvasirSEG/labelsTr")
NNUNET_PRED_DIR = Path(
    r"D:/nnUNet/nnUNet_results/Dataset501_KvasirSEG/"
    r"nnUNetTrainer_250epochs__nnUNetPlans__2d/fold_0/validation"
)
UNET_PRED_ROOT = ROOT / "results" / "preds_unet"
UNET_RUNS = ["aug_seed42", "aug_seed43", "aug_seed44"]
OUT_DIR = ROOT / "results"

# 8-connectivity: diagonal neighbours belong to the same region
STRUCTURE = np.ones((3, 3), dtype=int)

SIZE_GROUPS = [("small (<5%)", 0, 5), ("medium (5-15%)", 5, 15), ("large (>15%)", 15, 101)]


def load_binary(path):
    arr = np.array(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return (arr > 0).astype(np.uint8)


def keep_largest_component(pred):
    labels, n = ndimage.label(pred, structure=STRUCTURE)
    if n <= 1:
        return pred
    sizes = ndimage.sum(pred, labels, index=range(1, n + 1))
    return (labels == (int(np.argmax(sizes)) + 1)).astype(np.uint8)


def size_group(area_pct):
    for name, lo, hi in SIZE_GROUPS:
        if lo <= area_pct < hi:
            return name
    return SIZE_GROUPS[-1][0]


def evaluate_image(gt, pred, min_pred_px):
    """Return (list of per-lesion dicts, per-image dict)."""
    gt_lab, n_gt = ndimage.label(gt, structure=STRUCTURE)
    pr_lab, n_pr = ndimage.label(pred, structure=STRUCTURE)

    # drop tiny predicted specks if requested
    if min_pred_px > 0 and n_pr > 0:
        sizes = ndimage.sum(pred, pr_lab, index=range(1, n_pr + 1))
        for k, s in enumerate(sizes, start=1):
            if s < min_pred_px:
                pr_lab[pr_lab == k] = 0
        pr_lab, n_pr = ndimage.label(pr_lab > 0, structure=STRUCTURE)

    total_px = gt.size
    lesions = []
    for g in range(1, n_gt + 1):
        lesion = gt_lab == g
        touching = np.unique(pr_lab[lesion])
        touching = touching[touching > 0]
        if len(touching) > 0:
            pred_region = np.isin(pr_lab, touching)
            inter = np.logical_and(lesion, pred_region).sum()
            union = np.logical_or(lesion, pred_region).sum()
            iou = inter / union
        else:
            iou = 0.0
        area = int(lesion.sum())
        lesions.append({
            "lesion_id": g,
            "area_px": area,
            "area_pct": round(100.0 * area / total_px, 2),
            "size_group": size_group(100.0 * area / total_px),
            "detected_any": int(len(touching) > 0),
            "lesion_iou": round(float(iou), 4),
            "detected_iou50": int(iou >= 0.5),
        })

    n_fp = 0
    for p in range(1, n_pr + 1):
        if not np.any(gt_lab[pr_lab == p] > 0):
            n_fp += 1

    image_row = {
        "n_gt_lesions": n_gt,
        "n_pred_components": n_pr,
        "n_detected": sum(l["detected_any"] for l in lesions),
        "n_fp_components": n_fp,
    }
    return lesions, image_row


def summarize(lesion_rows, image_rows):
    """One summary dict per size group plus 'all'."""
    out = []
    n_images = len(image_rows)
    fp_total = sum(r["n_fp_components"] for r in image_rows)
    imgs_with_fp = sum(1 for r in image_rows if r["n_fp_components"] > 0)
    for name in ["all"] + [g[0] for g in SIZE_GROUPS]:
        rows = lesion_rows if name == "all" else [r for r in lesion_rows if r["size_group"] == name]
        n = len(rows)
        out.append({
            "size_group": name,
            "n_lesions": n,
            "sensitivity_any": round(sum(r["detected_any"] for r in rows) / n, 4) if n else float("nan"),
            "sensitivity_iou50": round(sum(r["detected_iou50"] for r in rows) / n, 4) if n else float("nan"),
            # false positives are counted per image, so they are reported for "all" only
            "fp_per_image": round(fp_total / n_images, 4) if name == "all" else "",
            "images_with_fp": imgs_with_fp if name == "all" else "",
        })
    return out


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Lesion-level evaluation for U-Net and nnU-Net")
    parser.add_argument("--min-pred-px", type=int, default=0,
                        help="Ignore predicted components smaller than this many pixels (default 0 = keep all)")
    args = parser.parse_args()

    assert GT_DIR.is_dir(), f"Ground-truth folder not found: {GT_DIR}"
    assert NNUNET_PRED_DIR.is_dir(), f"nnU-Net prediction folder not found: {NNUNET_PRED_DIR}"

    models = {run: UNET_PRED_ROOT / run for run in UNET_RUNS}
    models["nnunet"] = NNUNET_PRED_DIR

    # the 200 validation cases = the nnU-Net validation PNGs (summary.json is ignored by the glob)
    cases = sorted(p.stem for p in NNUNET_PRED_DIR.glob("*.png"))
    assert len(cases) == 200, f"Expected 200 nnU-Net predictions, found {len(cases)}"
    for name, d in models.items():
        missing = [c for c in cases if not (d / f"{c}.png").exists()]
        assert not missing, f"{name}: {len(missing)} predictions missing, e.g. {missing[:3]}"

    gts = {c: load_binary(GT_DIR / f"{c}.png") for c in cases}

    # ground-truth diagnostics: how many images have more than one polyp, and tiny fragments
    n_per_image = [ndimage.label(g, structure=STRUCTURE)[1] for g in gts.values()]
    all_gt_sizes = []
    for g in gts.values():
        lab, n = ndimage.label(g, structure=STRUCTURE)
        all_gt_sizes += list(ndimage.sum(g, lab, index=range(1, n + 1))) if n else []
    print(f"Ground truth: {sum(n_per_image)} lesions in {len(cases)} images; "
          f"{sum(1 for n in n_per_image if n > 1)} images have more than one lesion; "
          f"{sum(1 for s in all_gt_sizes if s < 50)} lesions are smaller than 50 px")

    per_lesion_all, per_image_all, summary_all = [], [], []
    for name, pred_dir in models.items():
        for post in ["none", "lcc"]:
            model_name = name if post == "none" else f"{name}+lcc"
            lesion_rows, image_rows = [], []
            for c in cases:
                pred = load_binary(pred_dir / f"{c}.png")
                assert pred.shape == gts[c].shape, f"{model_name}/{c}: shape {pred.shape} vs GT {gts[c].shape}"
                if post == "lcc":
                    pred = keep_largest_component(pred)
                lesions, img = evaluate_image(gts[c], pred, args.min_pred_px)
                for l in lesions:
                    lesion_rows.append({"model": model_name, "image": c, **l})
                image_rows.append({"model": model_name, "image": c, **img})
            per_lesion_all += lesion_rows
            per_image_all += image_rows
            for s in summarize(lesion_rows, image_rows):
                summary_all.append({"model": model_name, **s})

    write_csv(OUT_DIR / "lesion_level_per_lesion.csv", per_lesion_all)
    write_csv(OUT_DIR / "lesion_level_per_image.csv", per_image_all)
    write_csv(OUT_DIR / "lesion_level_summary.csv", summary_all)

    # ---- printed table: U-Net as mean ± SD over seeds, nnU-Net single run ----
    def get(model, group, key):
        for r in summary_all:
            if r["model"] == model and r["size_group"] == group:
                return r[key]

    def fmt_unet(suffix, group, key):
        vals = [float(get(run + suffix, group, key)) for run in UNET_RUNS]
        return f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}"

    print()
    header = f"{'model':<14}{'group':<16}{'lesions':>8}  {'sens_any':>15}  {'sens_iou50':>15}  {'FP/image':>15}"
    print(header)
    print("-" * len(header))
    for suffix in ["", "+lcc"]:
        for group in ["all"] + [g[0] for g in SIZE_GROUPS]:
            n = get(UNET_RUNS[0] + suffix, group, "n_lesions")
            fp = fmt_unet(suffix, group, "fp_per_image") if group == "all" else ""
            print(f"{'U-Net' + suffix:<14}{group:<16}{n:>8}  {fmt_unet(suffix, group, 'sensitivity_any'):>15}  "
                  f"{fmt_unet(suffix, group, 'sensitivity_iou50'):>15}  {fp:>15}")
        for group in ["all"] + [g[0] for g in SIZE_GROUPS]:
            m = "nnunet" + suffix
            fp = f"{float(get(m, group, 'fp_per_image')):.3f}" if group == "all" else ""
            print(f"{'nnU-Net' + suffix:<14}{group:<16}{get(m, group, 'n_lesions'):>8}  "
                  f"{float(get(m, group, 'sensitivity_any')):>15.3f}  "
                  f"{float(get(m, group, 'sensitivity_iou50')):>15.3f}  {fp:>15}")
        print()

    print(f"Saved: {OUT_DIR / 'lesion_level_summary.csv'}")
    print(f"       {OUT_DIR / 'lesion_level_per_lesion.csv'}")
    print(f"       {OUT_DIR / 'lesion_level_per_image.csv'}")


if __name__ == "__main__":
    main()
