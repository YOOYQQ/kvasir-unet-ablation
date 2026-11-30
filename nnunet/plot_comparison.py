import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COMPARE_CSV = "D:/unet_project/results/compare_unet_vs_nnunet.csv"
OUT_PNG = "D:/unet_project/results/unet_vs_nnunet.png"

d = pd.read_csv(COMPARE_CSV)
groups = [("small (<5%)", d.polyp_area_pct < 5, "#1f77b4"),
          ("medium (5-15%)", (d.polyp_area_pct >= 5) & (d.polyp_area_pct <= 15), "#ff7f0e"),
          ("large (>15%)", d.polyp_area_pct > 15, "#2ca02c")]
fig, ax = plt.subplots(figsize=(6.5, 6.5))
for label, mask, color in groups:
    ax.scatter(d.dice_unet[mask], d.dice_nnunet[mask], s=28, alpha=0.75, color=color,
               edgecolors="k", linewidths=0.4, label=f"{label}, n={mask.sum()}")
ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
ax.text(0.06, 0.52, f"nnU-Net better:\n{(d.difference > 0).sum()} images", fontsize=10)
ax.text(0.96, 0.04, f"U-Net better: {(d.difference < 0).sum()} images", ha="right", fontsize=10)
ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="U-Net (aug, seed 42) Dice",
       ylabel="nnU-Net 2d (250 epochs) Dice", title="Per-image Dice on the same 200 validation images")
ax.grid(True, linestyle="--", alpha=0.4)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.08), fontsize=9)
fig.tight_layout()
fig.savefig(OUT_PNG, dpi=200)
print(f"Saved {OUT_PNG}")
