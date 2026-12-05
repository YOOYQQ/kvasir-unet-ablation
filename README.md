# U-Net for Polyp Segmentation on Kvasir-SEG
**Author:** Yousif Al-Qaysi, Baghdad, Iraq · <Teamng2023@Gmail.com>  
Research interest: small-lesion detection in 3D medical image segmentation.

A U-Net written from scratch in PyTorch for binary polyp segmentation, with a controlled ablation of data augmentation (3 seeds per setting), an analysis of where the model fails, and a benchmark against nnU-Net on the identical split.

## Results

Final-epoch validation metrics, mean ± sample SD over 3 seeds (42, 43, 44). Every run used the same split, model, loss, optimizer and schedule. Only augmentation differs.

| Setting           | Dice            | IoU             | Median s/epoch |
|-------------------|-----------------|-----------------|----------------|
| No augmentation   | 0.7975 ± 0.0051 | 0.7062 ± 0.0074 | 41.98          |
| With augmentation | 0.8426 ± 0.0066 | 0.7628 ± 0.0068 | 42.08          |

- Augmentation improved Dice by 0.045, about seven times the seed-to-seed SD. Every augmented run scored higher than every non-augmented run (worst augmented 0.835, best non-augmented 0.801).
- Without augmentation the model overfits. Training loss fell to about 0.06, while validation loss reached its minimum around epoch 30 and then rose. With augmentation the final losses stayed close (about 0.24 for training and 0.31 for validation).
- Augmentation did not change the training time per epoch.

![Validation Dice curves](results/val_dice_curves.png)

*Validation Dice during development. The 30-epoch runs used a fixed learning rate, which caused visible instability (for example, the drop at epoch 30 of the orange curve). The cosine schedule removed it. Only the 50-epoch cosine runs enter the results table.*

## Experiment design

| Item              | Value |
|-------------------|-------|
| Question          | Does data augmentation improve a from-scratch U-Net on Kvasir-SEG? |
| Varied factor     | Augmentation off / on |
| Fixed             | Model, split (`splits/split.json`), loss, optimizer, LR schedule, epochs, batch size |
| Repeats           | 3 seeds per setting. The seed changes weight initialisation and batch order, not the split. |
| Primary metric    | Validation Dice at the **final** epoch. The best epoch is not used, because picking it on the same validation set inflates the score. |
| Augmentation      | Horizontal/vertical flip, affine (±15°, ±5% shift, 0.9–1.1 scale), brightness/contrast jitter ±0.2. The geometric transforms are applied jointly to the image and the mask via `torchvision.transforms.v2`. |

Training recipe: input 256×256, Adam (lr 1e-4) with cosine annealing over 50 epochs, batch size 8, loss = BCE + soft Dice, threshold 0.5. Hardware: a single RTX 2070 Super (8 GB).

## Failure analysis

Model: `aug_seed42`, final epoch. Mean validation Dice is 0.844.

![Worst 13 validation samples](results/worst_13_samples.png)

*Green outline: ground truth. Red outline: prediction.*

| Failure type                                            | Count (of 13) |
|---------------------------------------------------------|---------------|
| Partial segmentation (only part of the polyp found)     | 3 |
| Polyp found accurately, plus a separate false positive  | 3 |
| Complete miss of a flat or low-contrast polyp           | 2 |
| Over-segmentation into surrounding mucosa or bubbles    | 2 |
| False positive on glare or debris, polyp mostly missed  | 1 |
| False positive on a mucosal fold                        | 1 |
| Two polyps in the image, one missed                     | 1 |

![Dice vs polyp area](results/dice_vs_polyp_area.png)

| Polyp size (% of image) | Images | Mean Dice | Median Dice | Dice < 0.5 |
|-------------------------|--------|-----------|-------------|------------|
| Small (< 5%)            | 44     | 0.761     | 0.885       | 7 (16%)    |
| Medium (5–15%)          | 90     | 0.875     | 0.933       | 3 (3%)     |
| Large (> 15%)           | 66     | 0.856     | 0.933       | 3 (5%)     |

Observations:

1. **Small polyps have a heavier failure tail, not a lower typical score.** Their median Dice is close to the other groups, but 16% of them score below 0.5, against 3–5% for larger polyps.
2. **Image-level Dice mixes up two different errors.** In several of the worst cases the polyp is outlined almost perfectly, and the low score comes from a separate false-positive region elsewhere in the image. For a small polyp, a false positive of similar size halves the Dice score even though the detection is correct. Lesion-level metrics (per-lesion sensitivity and false positives per image) would separate these cases.
3. **Failures are systematic.** 10 of the 13 worst images were also among the 13 worst for an independently trained model with the same recipe. These images are hard for this model, not unlucky for one run.
4. **Complete misses are not only small polyps.** Both images with Dice = 0 are flat, low-contrast polyps, and one of them covers 26% of the image.

## Comparison with nnU-Net

nnU-Net v2 (`2d` configuration, `nnUNetTrainer_250epochs`) was trained on the **same 800/200 split** (via `splits_final.json`) and the **same 256×256 inputs** (identical resizing and mask thresholding). This compares two complete recipes, not a single factor: nnU-Net differs in architecture, normalization, augmentation, optimizer, schedule and training length.

| Model | Runs | Dice | IoU | Training time per run |
|-------|------|------|-----|-----------------------|
| U-Net (this repo, with augmentation) | 3 seeds | 0.8426 ± 0.0066 | 0.7628 ± 0.0068 | ~35 min |
| nnU-Net `2d`, 250 epochs | 1 | **0.9113** | **0.8552** | ~7.1 h |

Both evaluated at the final epoch on the same 200 validation images; Dice and IoU are averaged per image. The gap (0.069) is about ten times the U-Net seed-to-seed SD, so it is clear despite nnU-Net being a single run. On an RTX 2070 Super, an nnU-Net epoch (250 iterations, batch size 49) took about 103 s.

![Per-image comparison](results/unet_vs_nnunet.png)

Per-image comparison uses `aug_seed42` for the U-Net. nnU-Net scored higher on 157 of 200 images.

| Polyp size | Images | U-Net mean Dice | nnU-Net mean Dice | U-Net Dice < 0.5 | nnU-Net Dice < 0.5 |
|------------|--------|-----------------|-------------------|------------------|--------------------|
| Small (< 5%) | 44 | 0.761 | 0.896 | 7 | 1 |
| Medium (5–15%) | 90 | 0.875 | 0.932 | 3 | 1 |
| Large (> 15%) | 66 | 0.856 | 0.894 | 3 | 3 |

Observations:

1. **The largest gain is on small polyps.** Severe failures on small polyps dropped from 7 to 1 of 44.
2. **The error type changes.** Most of the U-Net's worst cases (visual inspection) were false-positive regions or over-segmentation. In 8 of nnU-Net's 13 worst cases, missed pixels outnumber false-positive pixels: its remaining errors are mostly under-segmentation (e.g. a polyp covering 61.5% of the image with 0 false-positive pixels and Dice 0.30).
3. **Only 6 of the 13 worst images are shared.** Failures are systematic for a given recipe, but a different recipe fails on different images.
4. **One image is hard for both.** Of the two U-Net complete misses (Dice = 0), nnU-Net solved one (0.94) but not the other, a large flat polyp (0.24).
5. An early 5-epoch nnU-Net run appeared weaker on very large polyps; this disappeared at 250 epochs and was an effect of under-training.

## Lesion-level evaluation

Image-level Dice mixes two different errors: missing a polyp, and predicting an extra region somewhere else. Here every connected region of the ground truth counts as one lesion (213 lesions in the 200 validation images; 11 images contain more than one polyp, checked visually) and every connected region of a prediction counts as one component (8-connectivity).

- **Sensitivity (any overlap):** a lesion is detected if any predicted pixel touches it.
- **Sensitivity (IoU ≥ 0.5):** stricter; the lesion and the predicted components touching it must have IoU ≥ 0.5.
- **FP per image:** predicted components that touch no lesion, averaged over the 200 images.

Size groups use the lesion's own area (% of the 256×256 image), so a small polyp in a multi-polyp image counts as small. U-Net: mean ± sample SD over the three augmented seeds; nnU-Net: one run.

| Model | Lesions | Sensitivity (any) | Sensitivity (IoU ≥ 0.5) | FP per image |
|---|---|---|---|---|
| U-Net | 213 | 0.986 ± 0.005 | 0.856 ± 0.016 | 1.76 ± 0.25 |
| nnU-Net | 213 | 0.986 | 0.925 | 0.095 |

By lesion size, sensitivity at IoU ≥ 0.5:

| Size | Lesions | U-Net | nnU-Net |
|---|---|---|---|
| Small (< 5%) | 56 | 0.744 ± 0.041 | 0.875 |
| Medium (5–15%) | 92 | 0.920 ± 0.013 | 0.967 |
| Large (> 15%) | 65 | 0.862 ± 0.015 | 0.908 |

1. **Both models find almost every polyp.** Each misses about 3 of 213 lesions. The image-level Dice gap (0.84 vs 0.91) does not come from polyps the U-Net fails to detect.
2. **The gap comes from false positives and boundaries.** The U-Net predicts about 18 times more false-positive regions per image. About two thirds of them are specks: ignoring predicted components under 20 px lowers U-Net FP per image to 0.60 ± 0.04 (nnU-Net 0.06), so the difference remains about tenfold. nnU-Net also outlines lesions more accurately, most clearly for small polyps (0.875 vs 0.744 at IoU ≥ 0.5).
3. **On small polyps nnU-Net does not detect more.** Any-overlap sensitivity for small lesions is 0.946 (nnU-Net) vs 0.958 ± 0.010 (U-Net), a difference of under one lesion. Its gain on small polyps in the image-level analysis comes from cleaner masks, not from finding polyps the U-Net missed.

### Keeping the largest connected component

Post-processing that keeps only the largest predicted component, applied to the same predictions:

| Model | Sensitivity (any) | Sensitivity (any), small | FP per image |
|---|---|---|---|
| U-Net + LCC | 0.917 ± 0.007 | 0.768 ± 0.018 | 0.030 ± 0.005 |
| nnU-Net + LCC | 0.939 | 0.821 | 0.000 |

It removes almost all false positives, but it cannot be used here. With one component per image, sensitivity can be at most 200 / 213 = 0.939, because 11 images contain several polyps; the lost lesions are mostly small ones. nnU-Net reaches exactly this ceiling. The U-Net falls below it, because in about 6 images the largest component was a false positive and the real polyp was removed.

## Limitations

- Single dataset, single 80/20 split, and 200 validation images. There is no separate test set, so results are validation scores.
- Three seeds per setting. This is enough to show a difference of this size, but not for a formal statistical test.
- One run (no augmentation, seed 42) was trained while the machine was under other load. Its epochs were about 100 s instead of about 42 s. Dice is unaffected, and the reported time is the median across runs.
- GPU training is not fully deterministic. Two runs with an identical configuration and seed differed by about 0.01 Dice in a 30-epoch setting.

## Next steps

- Reducing false positives without losing multi-polyp images, e.g. a minimum component size or a confidence threshold per component instead of keeping only the largest component.
- 3D segmentation, as a step towards small lesions in 3D MRI. Done as a separate project: [hippocampus-2d-vs-3d](https://github.com/YOOYQQ/hippocampus-2d-vs-3d) compares nnU-Net `2d` and `3d_fullres` on MSD Hippocampus with 5-fold cross-validation (mean Dice 0.874 vs 0.888, `3d_fullres` better in all 5 folds).
- Small lesions in 3D. Done as a separate project: [liver-small-tumours-nnunet](https://github.com/YOOYQQ/liver-small-tumours-nnunet) compares nnU-Net `3d_lowres` and `3d_fullres` on MSD Liver tumours (5 folds, 853 tumours) with the same lesion-level evaluation used here, by tumour size: at equal VRAM, full resolution detects 71% vs 43% of tumours under 10 mm while Dice barely changes.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── unet.py                 # U-Net model
├── train.py                # training, summary, failure analysis
├── splits/split.json       # fixed 800/200 train/val split
├── nnunet/                 # nnU-Net comparison
│   ├── convert_kvasir.py   # Kvasir-SEG -> nnU-Net format (256x256 PNG, masks 0/1)
│   ├── make_split.py       # writes splits_final.json from splits/split.json
│   ├── read_results.py     # mean Dice/IoU and worst cases from summary.json
│   ├── compare_worst.py    # per-image U-Net vs nnU-Net comparison
│   └── plot_comparison.py  # results/unet_vs_nnunet.png
├── lesion/                 # lesion-level evaluation
│   ├── predict_masks.py    # saves U-Net validation masks (0/1 PNG)
│   ├── lesion_eval.py      # per-lesion sensitivity, FP per image, LCC
│   └── show_multi_lesion.py # results/multi_lesion_check.png
└── results/
    ├── summary.csv
    ├── val_per_image_analysis.csv
    ├── val_dice_curves.png
    ├── worst_13_samples.png
    ├── dice_vs_polyp_area.png
    ├── compare_unet_vs_nnunet.csv
    ├── unet_vs_nnunet.png
    ├── lesion_level_summary.csv
    ├── lesion_level_per_lesion.csv
    ├── lesion_level_per_image.csv
    └── multi_lesion_check.png
```

## Usage

1. Download Kvasir-SEG from the [official page](https://datasets.simula.no/kvasir-seg) and place it so that the images are in `data/Kvasir-SEG/images/` and the masks are in `data/Kvasir-SEG/masks/`. The dataset is not redistributed here.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   For GPU training, install the CUDA build of PyTorch using the command from pytorch.org.

3. Run:

   ```bash
   python train.py                      # train all 6 runs (2 settings x 3 seeds), then summarize and analyze
   python train.py --mode summarize     # results table only
   python train.py --mode analyze --ckpt runs/aug_seed42/last.pth   # curves and failure analysis
   ```

   Completed runs are skipped automatically, so an interrupted job can be restarted.

4. To reproduce the nnU-Net comparison (in a separate environment with `nnunetv2` installed and the `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results` environment variables set; paths are constants at the top of each script):

   ```bash
   python nnunet/convert_kvasir.py
   nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
   python nnunet/make_split.py
   nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_250epochs
   python nnunet/read_results.py
   python nnunet/compare_worst.py
   python nnunet/plot_comparison.py
   ```

5. Lesion-level evaluation (U-Net environment; needs the nnU-Net validation predictions from step 4, and the paths at the top of `lesion/lesion_eval.py`):

   ```bash
   python lesion/predict_masks.py      # U-Net masks for the 3 augmented seeds -> results/preds_unet/
   python lesion/lesion_eval.py        # tables + CSV files in results/
   python lesion/lesion_eval.py --min-pred-px 20   # ignore specks under 20 px (overwrites the CSVs; rerun without it after)
   python lesion/show_multi_lesion.py  # check images with several polyps
   ```

## Citation

nnU-Net:

> F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, K. H. Maier-Hein. *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nature Methods 18, 203–211 (2021).

Dataset:

> D. Jha, P. H. Smedsrud, M. A. Riegler, P. Halvorsen, T. de Lange, D. Johansen, H. D. Johansen. *Kvasir-SEG: A Segmented Polyp Dataset.* International Conference on Multimedia Modeling (MMM), 2020.

The Kvasir-SEG dataset may be used for research and educational purposes only.
