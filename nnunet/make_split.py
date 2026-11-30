import json
from pathlib import Path

split = json.loads(Path("D:/unet_project/splits/split.json").read_text(encoding="utf-8"))
splits_final = [{
    "train": [Path(f).stem for f in split["train"]],
    "val": [Path(f).stem for f in split["val"]],
}]

out = Path("D:/nnUNet/nnUNet_preprocessed/Dataset501_KvasirSEG/splits_final.json")
out.write_text(json.dumps(splits_final, indent=2), encoding="utf-8")
print(len(splits_final[0]["train"]), len(splits_final[0]["val"]))  # expected: 800 200
