import csv
import json
from pathlib import Path

UNET_CSV = Path("D:/unet_project/results/val_per_image_analysis.csv")
NNUNET_FOLD = Path("D:/nnUNet/nnUNet_results/Dataset501_KvasirSEG/nnUNetTrainer_250epochs__nnUNetPlans__2d/fold_0")
OUT_CSV = Path("D:/unet_project/results/compare_unet_vs_nnunet.csv")
TOP_K = 13

# U-Net (aug_seed42): Dice per image from the analysis CSV
unet = {}
with open(UNET_CSV, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        unet[Path(row["filename"]).stem] = (float(row["dice"]), float(row["polyp_area_pct"]))

# nnU-Net: Dice per image from summary.json
summary = json.loads((NNUNET_FOLD / "validation" / "summary.json").read_text(encoding="utf-8"))
nnunet = {}
for case in summary["metric_per_case"]:
    name = Path(case["reference_file"]).name.replace(".png", "")
    nnunet[name] = case["metrics"]["1"]["Dice"]

assert set(unet) == set(nnunet), "The two models were not evaluated on the same 200 images"

worst_unet = sorted(unet, key=lambda n: unet[n][0])[:TOP_K]
worst_nnunet = sorted(nnunet, key=lambda n: nnunet[n])[:TOP_K]
shared = set(worst_unet) & set(worst_nnunet)

print(f"Images compared: {len(unet)}")
print(f"Shared among the worst {TOP_K}: {len(shared)}\n")

print(f"{'image':<28}{'area %':>8}{'U-Net':>9}{'nnU-Net':>9}  in worst of")
for name in sorted(set(worst_unet) | set(worst_nnunet), key=lambda n: unet[n][0]):
    tags = []
    if name in worst_unet:
        tags.append("U-Net")
    if name in worst_nnunet:
        tags.append("nnU-Net")
    print(f"{name:<28}{unet[name][1]:>8.1f}{unet[name][0]:>9.3f}{nnunet[name]:>9.3f}  {' + '.join(tags)}")

better = sum(nnunet[n] > unet[n][0] for n in unet)
worse = sum(nnunet[n] < unet[n][0] for n in unet)
print(f"\nnnU-Net better on {better} images, worse on {worse}, tied on {len(unet) - better - worse}")

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "polyp_area_pct", "dice_unet", "dice_nnunet", "difference"])
    for name in sorted(unet, key=lambda n: nnunet[n] - unet[n][0]):
        d_u, area = unet[name]
        writer.writerow([name, f"{area:.2f}", f"{d_u:.6f}", f"{nnunet[name]:.6f}", f"{nnunet[name] - d_u:.6f}"])
print(f"Saved per-image comparison to {OUT_CSV}")
