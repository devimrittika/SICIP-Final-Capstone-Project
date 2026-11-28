from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from medmnist import BloodMNIST
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def get_transforms(
    image_size: int,
    mean: List[float],
    std: List[float],
) -> Tuple[transforms.Compose, transforms.Compose]:
    """Create training and evaluation transforms.

    Rotations and flips are valid for microscopy blood cell smears because cell orientation
    under a microscope slide is arbitrary.
    """
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform


class BloodCellDataset(Dataset):
    """Thin wrapper around MedMNIST BloodMNIST returning (image_tensor, int_label)."""

    def __init__(
        self,
        split: str,
        root_dir: str,
        image_size: int,
        transform: transforms.Compose,
        download: bool = True,
    ) -> None:
        Path(root_dir).mkdir(parents=True, exist_ok=True)
        self.base_dataset = BloodMNIST(
            split=split,
            transform=transform,
            download=download,
            size=image_size,
            root=root_dir,
        )
        self.labels = self.base_dataset.labels.squeeze().astype(np.int64)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img, label = self.base_dataset[idx]
        return img, int(np.asarray(label).item())


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency normalized class weights for imbalanced training."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    config: Dict,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """Create train, val, and test DataLoaders along with training-set class weights."""
    data_cfg = config["data"]
    image_size = int(data_cfg["image_size"])
    root_dir = data_cfg["root_dir"]
    num_workers = int(data_cfg.get("num_workers", 0))
    num_classes = int(data_cfg["num_classes"])

    train_tf, eval_tf = get_transforms(image_size, data_cfg["mean"], data_cfg["std"])

    train_ds = BloodCellDataset("train", root_dir, image_size, train_tf, download=True)
    val_ds = BloodCellDataset("val", root_dir, image_size, eval_tf, download=True)
    test_ds = BloodCellDataset("test", root_dir, image_size, eval_tf, download=True)

    class_weights = compute_class_weights(train_ds.labels, num_classes)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, class_weights
