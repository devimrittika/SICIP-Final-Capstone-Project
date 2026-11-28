from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from medmnist import INFO, BloodMNIST
from PIL import Image

from src.utils import load_config


def download_bloodmnist(config: Dict[str, Any]) -> None:
    """Download BloodMNIST splits into data/raw and export sample test PNGs to data/samples."""
    data_cfg = config["data"]
    root_dir = Path(data_cfg["root_dir"])
    samples_dir = Path(data_cfg["samples_dir"])
    image_size = int(data_cfg["image_size"])
    samples_per_class = int(data_cfg.get("samples_per_class", 3))

    root_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    info = INFO[data_cfg["dataset_name"]]
    label_map = {int(k): v for k, v in info["label"].items()}

    print(f"Downloading BloodMNIST (size={image_size}x{image_size}) into '{root_dir}'...")
    datasets = {}
    for split in ("train", "val", "test"):
        ds = BloodMNIST(split=split, download=True, size=image_size, root=str(root_dir))
        datasets[split] = ds
        counts = Counter(int(lbl.item()) for lbl in ds.labels)
        print(f"\n[{split.upper()}] Total samples: {len(ds)}")
        for idx in sorted(label_map.keys()):
            print(f"  - Class {idx} ({label_map[idx]}): {counts.get(idx, 0)}")

    # Export representative unseen test images locally so CLI/UI can be tested immediately
    test_ds = datasets["test"]
    saved_counts: Dict[int, int] = {idx: 0 for idx in label_map}
    total_target = len(label_map) * samples_per_class
    total_saved = 0

    for i in range(len(test_ds)):
        img, lbl = test_ds[i]
        cls_idx = int(lbl.item())
        if saved_counts[cls_idx] < samples_per_class:
            saved_counts[cls_idx] += 1
            safe_name = label_map[cls_idx].replace(" ", "_")
            out_path = samples_dir / f"{safe_name}_{saved_counts[cls_idx]:02d}.png"
            if isinstance(img, Image.Image):
                img.save(out_path)
            else:
                Image.fromarray(img).save(out_path)
            total_saved += 1
        if total_saved >= total_target:
            break

    print(f"\nSaved {total_saved} sample test images to '{samples_dir}' for prediction/UI testing.")


def main() -> None:
    """CLI entrypoint for automated BloodMNIST fetching."""
    parser = argparse.ArgumentParser(description="Download BloodMNIST dataset into local data/ directory.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    args = parser.parse_args()

    config = load_config(args.config)
    download_bloodmnist(config)


if __name__ == "__main__":
    main()
