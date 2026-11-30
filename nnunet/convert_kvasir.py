import json
from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path("D:/unet_project/data/Kvasir-SEG")
SPLIT_PATH = Path("D:/unet_project/splits/split.json")
RAW = Path("D:/nnUNet/nnUNet_raw")
DATASET_NAME = "Dataset501_KvasirSEG"
SIZE = (256, 256)

out_dir = RAW / DATASET_NAME
(out_dir / "imagesTr").mkdir(parents=True, exist_ok=True)
(out_dir / "labelsTr").mkdir(parents=True, exist_ok=True)

split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
all_files = split["train"] + split["val"]

for fname in all_files:
    case_id = Path(fname).stem
    image = Image.open(SRC / "images" / fname).convert("RGB").resize(SIZE, Image.BILINEAR)
    mask = Image.open(SRC / "masks" / fname).convert("L").resize(SIZE, Image.NEAREST)
    mask = (np.array(mask) > 127).astype(np.uint8)
    image.save(out_dir / "imagesTr" / f"{case_id}_0000.png")
    Image.fromarray(mask).save(out_dir / "labelsTr" / f"{case_id}.png")

dataset_json = {
    "channel_names": {"0": "R", "1": "G", "2": "B"},
    "labels": {"background": 0, "polyp": 1},
    "numTraining": len(all_files),
    "file_ending": ".png",
}
(out_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")
print(f"Converted {len(all_files)} cases to {out_dir}")
