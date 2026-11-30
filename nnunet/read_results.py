import json
from pathlib import Path

import numpy as np

fold = Path("D:/nnUNet/nnUNet_results/Dataset501_KvasirSEG/nnUNetTrainer_250epochs__nnUNetPlans__2d/fold_0")
summary = json.loads((fold / "validation" / "summary.json").read_text(encoding="utf-8"))

rows = []
for case in summary["metric_per_case"]:
    name = Path(case["reference_file"]).stem
    m = case["metrics"]["1"]  # label 1 = polyp
    rows.append((name, m["Dice"], m["IoU"]))

dice = np.array([r[1] for r in rows])
iou = np.array([r[2] for r in rows])
print(f"cases: {len(rows)} | Dice: {dice.mean():.4f} | IoU: {iou.mean():.4f}")

rows.sort(key=lambda r: r[1])
for name, d, i in rows[:13]:
    print(f"{name} | Dice: {d:.4f} | IoU: {i:.4f}")
