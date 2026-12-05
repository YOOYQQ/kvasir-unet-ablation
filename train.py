import argparse
import csv
import json
from pathlib import Path
import random
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2
import torchvision.transforms.functional as TF

from unet import UNet

ROOT = Path(__file__).resolve().parent
IMG_DIR = ROOT / "data" / "Kvasir-SEG" / "images"
MASK_DIR = ROOT / "data" / "Kvasir-SEG" / "masks"
SPLIT_PATH = ROOT / "splits" / "split.json"

train_tf = v2.Compose([
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomVerticalFlip(p=0.5),
    v2.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    v2.ColorJitter(brightness=0.2, contrast=0.2),
])


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SegmentationDataset(Dataset):
    def __init__(self, img_dir, mask_dir, filenames, img_size=(256, 256), threshold=127, augment=False):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.filenames = filenames
        self.img_size = img_size
        self.threshold = threshold
        self.augment = augment

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img_path = self.img_dir / fname
        mask_path = self.mask_dir / fname

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for image: {fname}")

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = image.resize(self.img_size, Image.BILINEAR)
        mask = mask.resize(self.img_size, Image.NEAREST)

        img_tensor = TF.to_tensor(image).float()
        mask_np = np.array(mask, dtype=np.float32)

        thresh = self.threshold if mask_np.max() > 1.0 else 0.5
        mask_tensor = torch.from_numpy((mask_np > thresh).astype(np.float32)).unsqueeze(0)

        if self.augment:
            tv_img = tv_tensors.Image(img_tensor)
            tv_mask = tv_tensors.Mask(mask_tensor)
            tv_img, tv_mask = train_tf(tv_img, tv_mask)
            img_tensor = tv_img.as_subclass(torch.Tensor)
            mask_tensor = tv_mask.as_subclass(torch.Tensor)

        return img_tensor, mask_tensor


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        inter = (probs * targets).sum(dims)
        total = probs.sum(dims) + targets.sum(dims)
        dice = (2.0 * inter + self.smooth) / (total + self.smooth)
        return bce + (1.0 - dice.mean())


@torch.no_grad()
def dice_iou(logits, targets, eps=1e-7):
    preds = (logits > 0.0).float()
    dims = (1, 2, 3)
    inter = (preds * targets).sum(dims)
    p_sum = preds.sum(dims)
    t_sum = targets.sum(dims)
    union = p_sum + t_sum - inter
    dice = (2.0 * inter + eps) / (p_sum + t_sum + eps)
    iou = (inter + eps) / (union + eps)
    return dice, iou


def prepare_paths_and_split(out_dir):
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    assert IMG_DIR.is_dir(), f"Image directory does not exist: {IMG_DIR}"
    assert MASK_DIR.is_dir(), f"Masks directory does not exist: {MASK_DIR}"

    img_names = sorted(p.name for p in IMG_DIR.iterdir() if p.is_file())
    mask_names = sorted(p.name for p in MASK_DIR.iterdir() if p.is_file())
    assert len(img_names) > 0, f"No image files found in: {IMG_DIR}"
    assert img_names == mask_names, "Image and mask file names do not match!"
    print(f"Number of images: {len(img_names)}")

    if not SPLIT_PATH.exists():
        names = img_names.copy()
        random.Random(42).shuffle(names)
        n_val = len(names) // 5
        split = {"train": names[n_val:], "val": names[:n_val]}
        SPLIT_PATH.write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Created {SPLIT_PATH}")

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    assert not (set(split["train"]) & set(split["val"])), "There is an overlap between train and val sets!"
    print(f"train: {len(split['train'])}, val: {len(split['val'])}")
    return split


def train(use_aug: bool, seed: int):
    exp_name = f"{'aug' if use_aug else 'noaug'}_seed{seed}"
    out_dir = ROOT / "runs" / exp_name
    epochs, lr, batch_size = 50, 1e-4, 8

    set_seed(seed)
    split = prepare_paths_and_split(out_dir)

    config = {
        "exp_name": exp_name,
        "model": "UNet",
        "img_size": [256, 256],
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "loss": "BCE+Dice",
        "scheduler": "cosine",
        "augmentation": use_aug,
        "seed": seed,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    train_dataset = SegmentationDataset(
        IMG_DIR,
        MASK_DIR,
        split["train"],
        img_size=(256, 256),
        augment=use_aug,
    )
    val_dataset = SegmentationDataset(
        IMG_DIR,
        MASK_DIR,
        split["val"],
        img_size=(256, 256),
        augment=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=pin_mem,
    )

    model = UNet(in_channels=3, out_classes=1).to(device)
    criterion = BCEDiceLoss(smooth=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_dice = -1.0
    log_path = out_dir / "log.csv"

    with open(log_path, "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_dice", "val_iou", "lr", "epoch_time"])

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            model.train()
            running_train_loss = 0.0
            for images, masks in train_loader:
                images = images.to(device, non_blocking=pin_mem)
                masks = masks.to(device, non_blocking=pin_mem)

                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, masks)
                loss.backward()
                optimizer.step()

                running_train_loss += loss.item() * images.size(0)

            train_loss = running_train_loss / len(train_dataset)

            model.eval()
            running_val_loss = 0.0
            all_dice = []
            all_iou = []

            with torch.no_grad():
                for images, masks in val_loader:
                    images = images.to(device, non_blocking=pin_mem)
                    masks = masks.to(device, non_blocking=pin_mem)

                    logits = model(images)
                    val_loss_batch = criterion(logits, masks)
                    running_val_loss += val_loss_batch.item() * images.size(0)

                    batch_dice, batch_iou = dice_iou(logits, masks)
                    all_dice.extend(batch_dice.cpu().tolist())
                    all_iou.extend(batch_iou.cpu().tolist())

            val_loss = running_val_loss / len(val_dataset)
            val_dice = float(np.mean(all_dice)) if len(all_dice) > 0 else 0.0
            val_iou = float(np.mean(all_iou)) if len(all_iou) > 0 else 0.0
            current_lr = f"{optimizer.param_groups[0]['lr']:.2e}"
            elapsed = time.time() - t0

            torch.save(model.state_dict(), out_dir / "last.pth")
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                torch.save(model.state_dict(), out_dir / "best.pth")

            writer.writerow([
                epoch,
                f"{train_loss:.6f}",
                f"{val_loss:.6f}",
                f"{val_dice:.6f}",
                f"{val_iou:.6f}",
                current_lr,
                f"{elapsed:.2f}",
            ])
            log_file.flush()

            print(
                f"[{exp_name}] Epoch [{epoch:02d}/{epochs}] | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val Dice: {val_dice:.4f} | Val IoU: {val_iou:.4f} | "
                f"LR: {current_lr} | Time: {elapsed:.2f}s"
            )

            scheduler.step()


# ==============================================================================
# Statistical aggregation section (*_seed*), visualization, and analysis of the 13 worst-performing images
# ==============================================================================

def _read_log_rows(log_path: Path):
    rows = []
    with open(log_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def summarize_seed_runs():
    runs_dir = ROOT / "runs"
    analysis_dir = runs_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    matched_dirs = sorted(p for p in runs_dir.glob("*_seed*") if p.is_dir() and (p / "log.csv").exists())
    if not matched_dirs:
        print("No matching directories found for pattern *_seed* with log.csv.")
        return

    grouped = {"noaug": [], "aug": []}
    per_run_records = []

    for run_dir in matched_dirs:
        rows = _read_log_rows(run_dir / "log.csv")
        if not rows:
            continue
        last_row = rows[-1]
        last_dice = float(last_row["val_dice"])
        last_iou = float(last_row["val_iou"])
        best_dice = max(float(r["val_dice"]) for r in rows)
        med_time = float(np.median([float(r["epoch_time"]) for r in rows if "epoch_time" in r and r["epoch_time"] != ""])) if any("epoch_time" in r for r in rows) else 0.0

        name = run_dir.name
        setting = "aug" if name.startswith("aug_") else "noaug"
        seed_part = name.split("_seed")[-1]

        rec = {
            "run_name": name,
            "setting": setting,
            "seed": seed_part,
            "epochs_logged": len(rows),
            "last_val_dice": last_dice,
            "last_val_iou": last_iou,
            "best_val_dice": best_dice,
            "median_epoch_time": med_time,
        }
        per_run_records.append(rec)
        grouped[setting].append(rec)

    ddof_val = 1
    summary_rows = []
    print("\n=== Ablation Results Table (final epoch across available seeds) ===")
    print(f"{'Setting':<10} | {'N Seeds':<7} | {'Last Dice (Mean ± SD)':<24} | {'Last IoU (Mean ± SD)':<24} | {'Median Time/Ep (s)':<18}")
    print("-" * 105)

    for setting in ["noaug", "aug"]:
        items = grouped[setting]
        if not items:
            continue
        dices = np.array([x["last_val_dice"] for x in items], dtype=float)
        ious = np.array([x["last_val_iou"] for x in items], dtype=float)
        bests = np.array([x["best_val_dice"] for x in items], dtype=float)
        times = np.array([x["median_epoch_time"] for x in items], dtype=float)

        cur_ddof = ddof_val if len(items) > 1 else 0
        dice_mean, dice_std = float(np.mean(dices)), float(np.std(dices, ddof=cur_ddof))
        iou_mean, iou_std = float(np.mean(ious)), float(np.std(ious, ddof=cur_ddof))
        best_mean, best_std = float(np.mean(bests)), float(np.std(bests, ddof=cur_ddof))
        time_med = float(np.median(times))

        print(
            f"{setting:<10} | {len(items):<7} | "
            f"{dice_mean:.4f} ± {dice_std:.4f}        | "
            f"{iou_mean:.4f} ± {iou_std:.4f}       | "
            f"{time_med:>13.2f}s"
        )

        summary_rows.append({
            "setting": setting,
            "n_seeds": len(items),
            "seeds": ",".join(x["seed"] for x in items),
            "last_val_dice_mean": f"{dice_mean:.6f}",
            "last_val_dice_std": f"{dice_std:.6f}",
            "last_val_dice_formatted": f"{dice_mean:.4f} ± {dice_std:.4f}",
            "last_val_iou_mean": f"{iou_mean:.6f}",
            "last_val_iou_std": f"{iou_std:.6f}",
            "last_val_iou_formatted": f"{iou_mean:.4f} ± {iou_std:.4f}",
            "best_val_dice_formatted": f"{best_mean:.4f} ± {best_std:.4f}",
            "median_epoch_time_sec": f"{time_med:.2f}",
        })

    print("\nDetailed Results for Each Run:")
    for r in per_run_records:
        print(
            f"  - {r['run_name']} (epochs={r['epochs_logged']}): "
            f"last_dice={r['last_val_dice']:.4f}, last_iou={r['last_val_iou']:.4f}, "
            f"best_dice={r['best_val_dice']:.4f}, median_time={r['median_epoch_time']:.2f}s"
        )

    out_csv_analysis = analysis_dir / "summary.csv"
    out_csv_runs = runs_dir / "summary.csv"
    fieldnames = [
        "setting",
        "n_seeds",
        "seeds",
        "last_val_dice_mean",
        "last_val_dice_std",
        "last_val_dice_formatted",
        "last_val_iou_mean",
        "last_val_iou_std",
        "last_val_iou_formatted",
        "best_val_dice_formatted",
        "median_epoch_time_sec",
    ]

    for target_csv in [out_csv_analysis, out_csv_runs]:
        with open(target_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"\nSummary results saved to: {out_csv_analysis} and {out_csv_runs}")


def _read_log_val_dice(log_path: Path):
    epochs, val_dices = [], []
    for row in _read_log_rows(log_path):
        epochs.append(int(row["epoch"]))
        val_dices.append(float(row["val_dice"]))
    return epochs, val_dices


def plot_val_dice_curves(analysis_dir: Path):
    runs_dir = ROOT / "runs"
    candidate_runs = [
        ("exp01_baseline", "Baseline (30 ep, no aug)"),
        ("exp02_aug", "Augmentation (30 ep, fixed LR)"),
        ("exp03_aug_cosine50", "Augmentation + Cosine (50 ep)"),
        ("noaug_seed42", "No-Aug Cosine (seed 42)"),
        ("aug_seed42", "Aug Cosine (seed 42)"),
    ]

    plt.figure(figsize=(10, 6))
    plotted = 0
    for folder_name, label in candidate_runs:
        log_file = runs_dir / folder_name / "log.csv"
        if log_file.exists():
            ep, dices = _read_log_val_dice(log_file)
            if ep:
                plt.plot(ep, dices, linewidth=2, label=f"{label} (last={dices[-1]:.4f})")
                plotted += 1

    if plotted == 0:
        print("No log.csv files found for plotting val_dice curves.")
        plt.close()
        return

    plt.title("Validation Dice Curves Comparison", fontsize=13)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Validation Dice", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()

    save_path = analysis_dir / "val_dice_curves.png"
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"The val_dice comparison curve has been saved to: {save_path}")


@torch.no_grad()
def analyze_worst_samples(checkpoint_path: Path, analysis_dir: Path, top_k: int = 13):
    assert checkpoint_path.exists(), f"Weight file does not exist: {checkpoint_path}"
    assert SPLIT_PATH.exists(), f"Split file does not exist: {SPLIT_PATH}"

    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    val_filenames = split["val"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_channels=3, out_classes=1).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    val_dataset = SegmentationDataset(IMG_DIR, MASK_DIR, val_filenames, img_size=(256, 256), augment=False)
    records = []

    for idx, fname in enumerate(val_filenames):
        img_tensor, mask_tensor = val_dataset[idx]
        inp = img_tensor.unsqueeze(0).to(device)
        gt = mask_tensor.unsqueeze(0).to(device)

        logits = model(inp)
        dice_val, iou_val = dice_iou(logits, gt)
        pred_mask = (logits > 0.0).float().squeeze().cpu().numpy()
        gt_mask = mask_tensor.squeeze().numpy()
        img_np = np.transpose(img_tensor.numpy(), (1, 2, 0))

        total_px = gt_mask.size
        polyp_px = int(gt_mask.sum())
        polyp_pct = (polyp_px / total_px) * 100.0

        if polyp_pct < 5.0:
            size_cat = "small (<5%)"
        elif polyp_pct <= 15.0:
            size_cat = "medium (5-15%)"
        else:
            size_cat = "large (>15%)"

        records.append({
            "filename": fname,
            "dice": float(dice_val.item()),
            "iou": float(iou_val.item()),
            "polyp_area_px": polyp_px,
            "polyp_area_pct": polyp_pct,
            "size_category": size_cat,
            "image": img_np,
            "gt_mask": gt_mask,
            "pred_mask": pred_mask,
        })

    records.sort(key=lambda r: r["dice"])

    csv_path = analysis_dir / "val_per_image_analysis.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "filename", "dice", "iou", "polyp_area_px", "polyp_area_pct", "size_category"])
        for rank, r in enumerate(records, start=1):
            writer.writerow([
                rank,
                r["filename"],
                f"{r['dice']:.6f}",
                f"{r['iou']:.6f}",
                r["polyp_area_px"],
                f"{r['polyp_area_pct']:.2f}",
                r["size_category"],
            ])
    print(f"The analysis table for all images has been saved to: {csv_path}")

    worst_records = records[:top_k]
    print(f"\n--- Worst {len(worst_records)} Images from ({checkpoint_path.parent.name}/{checkpoint_path.name}) ---")
    for i, r in enumerate(worst_records, start=1):
        print(
            f"{i:02d}. {r['filename']} | Dice: {r['dice']:.4f} | IoU: {r['iou']:.4f} | "
            f"Polyp Area: {r['polyp_area_px']} px ({r['polyp_area_pct']:.2f}%) [{r['size_category']}]"
        )

    cols = 4
    rows = (len(worst_records) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for ax_idx, ax in enumerate(axes):
        if ax_idx >= len(worst_records):
            ax.axis("off")
            continue
        r = worst_records[ax_idx]
        ax.imshow(r["image"])
        ax.contour(r["gt_mask"], levels=[0.5], colors="lime", linewidths=1.8)
        ax.contour(r["pred_mask"], levels=[0.5], colors="red", linewidths=1.8)
        ax.set_title(
            f"#{ax_idx+1}: {r['filename']}\nDice={r['dice']:.3f} | Area={r['polyp_area_pct']:.1f}%",
            fontsize=9,
        )
        ax.axis("off")

    fig.suptitle(
        f"Worst {len(worst_records)} Validation Samples (Green=GT, Red=Pred)\nModel: {checkpoint_path.parent.name}/{checkpoint_path.name}",
        fontsize=12,
    )
    plt.tight_layout()
    worst_grid_path = analysis_dir / f"worst_{top_k}_samples.png"
    plt.savefig(worst_grid_path, dpi=200)
    plt.close()
    print(f"The grid image for the worst {top_k} samples has been saved to: {worst_grid_path}")

    areas = [r["polyp_area_pct"] for r in records]
    dices = [r["dice"] for r in records]
    mean_dice = float(np.mean(dices))

    plt.figure(figsize=(8, 5))
    plt.scatter(areas, dices, alpha=0.75, edgecolors="k", linewidths=0.5)
    plt.axhline(mean_dice, color="red", linestyle="--", linewidth=1.5, label=f"Mean Dice = {mean_dice:.4f}")
    plt.title("Dice Score vs. Polyp Area (% of Image)", fontsize=12)
    plt.xlabel("Polyp Area (% of 256x256 Image)", fontsize=11)
    plt.ylabel("Dice Score", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    scatter_path = analysis_dir / "dice_vs_polyp_area.png"
    plt.savefig(scatter_path, dpi=200)
    plt.close()
    print(f"The Dice vs. polyp area plot has been saved to: {scatter_path}")


def run_analysis(ckpt_arg: str = None):
    analysis_dir = ROOT / "runs" / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    summarize_seed_runs()
    plot_val_dice_curves(analysis_dir)

    if ckpt_arg:
        ckpt_path = Path(ckpt_arg)
    else:
        preferred = [
            ROOT / "runs" / "aug_seed42" / "last.pth",
            ROOT / "runs" / "exp03_aug_cosine50" / "last.pth",
            ROOT / "runs" / "exp02_aug" / "last.pth",
            ROOT / "runs" / "exp01_baseline" / "last.pth",
        ]
        ckpt_path = next((p for p in preferred if p.exists()), preferred[0])

    analyze_worst_samples(ckpt_path, analysis_dir, top_k=13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="U-Net Training, Summary, and Failure Analysis")
    parser.add_argument(
        "--mode",
        choices=["train", "analyze", "summarize"],
        default="train",
        help="train: Run experiments then aggregate and analyze | summarize: Generate summary.csv only | analyze: Aggregate and visualize analysis of the 13 worst-performing images",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Custom path for the weight file (e.g., runs/aug_seed42/last.pth)",
    )
    args = parser.parse_args()

    if args.mode == "summarize":
        summarize_seed_runs()
    elif args.mode == "analyze":
        run_analysis(args.ckpt)
    else:
        for seed in [42, 43, 44]:
            for use_aug in [False, True]:
                log = ROOT / "runs" / f"{'aug' if use_aug else 'noaug'}_seed{seed}" / "log.csv"
                if log.exists():
                    with open(log, encoding="utf-8") as f:
                        n_lines = sum(1 for _ in f)
                    if n_lines == 51:
                        print(f"skip: {log.parent.name}")
                        continue
                train(use_aug, seed)
        run_analysis(args.ckpt)