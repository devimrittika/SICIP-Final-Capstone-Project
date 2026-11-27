from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
import yaml

from src.dataset import BloodCellDataset, get_transforms
from src.gradcam import GradCAM, create_gradcam_visuals
from src.model import build_model, get_gradcam_target_layer


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def denormalize_image(tensor_img: torch.Tensor, mean: List[float], std: List[float]) -> np.ndarray:
    """Convert normalized (C, H, W) tensor back to uint8 RGB numpy array (H, W, C)."""
    img = tensor_img.detach().cpu().clone()
    for c in range(3):
        img[c] = img[c] * std[c] + mean[c]
    img = torch.clamp(img, 0.0, 1.0).permute(1, 2, 0).numpy()
    return (img * 255.0).astype(np.uint8)


@torch.no_grad()
def run_evaluation(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
) -> Dict:
    """Run model over a DataLoader and compute multi-class metrics and predictions."""
    model.eval()
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device)
        logits = model(images)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        all_targets.extend(targets.numpy().tolist())
        all_preds.extend(preds.tolist())
        all_probs.append(probs)

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_prob = np.vstack(all_probs)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    y_true_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    roc_auc_ovr = float(roc_auc_score(y_true_bin, y_prob, multi_class="ovr", average="macro"))

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "roc_auc_ovr": roc_auc_ovr,
        "classification_report": report_dict,
        "confusion_matrix": cm,
    }


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    out_path: Path,
    title: str = "Test Set Confusion Matrix",
) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=11)
    plt.ylabel("True Class", fontsize=11)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    out_path: Path,
) -> None:
    y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    plt.figure(figsize=(9, 7))
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        cls_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC = {cls_auc:.3f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.0, label="Random Chance")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate", fontsize=11)
    plt.title("Multi-Class ROC Curves (One-vs-Rest)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=8.5)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_gradcam_grid(
    model: nn.Module,
    backbone: str,
    dataset: BloodCellDataset,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    mean: List[float],
    std: List[float],
    device: torch.device,
    out_path: Path,
    alpha: float = 0.45,
) -> None:
    """Save a summary grid showing 1 correct prediction per class plus up to 2 misclassifications."""
    selected_indices: List[Tuple[int, str]] = []

    # 1 correct high-confidence sample per class
    for cls_idx in range(len(class_names)):
        matches = np.where((y_true == cls_idx) & (y_pred == cls_idx))[0]
        if len(matches) > 0:
            best_local = matches[int(np.argmax(y_prob[matches, cls_idx]))]
            selected_indices.append((int(best_local), "Correct"))

    # Up to 2 misclassified failure cases for error analysis
    mistakes = np.where(y_true != y_pred)[0]
    if len(mistakes) > 0:
        # Pick highest-confidence mistakes (most informative failure cases)
        mistake_confs = np.max(y_prob[mistakes], axis=1)
        top_mistakes = mistakes[np.argsort(-mistake_confs)[:2]]
        for idx in top_mistakes:
            selected_indices.append((int(idx), "Misclassified"))

    target_layer = get_gradcam_target_layer(model, backbone)
    gradcam = GradCAM(model, target_layer)

    n_rows = len(selected_indices)
    fig, axes = plt.subplots(n_rows, 3, figsize=(10, 3.0 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    try:
        for row_idx, (ds_idx, tag) in enumerate(selected_indices):
            img_tensor, true_lbl = dataset[ds_idx]
            heatmap, pred_lbl, probs = gradcam.generate(img_tensor.unsqueeze(0).to(device))
            rgb_uint8 = denormalize_image(img_tensor, mean, std)
            heatmap_rgb, overlay = create_gradcam_visuals(rgb_uint8, heatmap, alpha=alpha)
            conf = float(probs[pred_lbl].item()) * 100.0

            axes[row_idx, 0].imshow(rgb_uint8)
            axes[row_idx, 0].set_title(f"[{tag}] True: {class_names[true_lbl]}", fontsize=9)
            axes[row_idx, 1].imshow(heatmap_rgb)
            axes[row_idx, 1].set_title("Grad-CAM Heatmap", fontsize=9)
            axes[row_idx, 2].imshow(overlay)
            axes[row_idx, 2].set_title(
                f"Pred: {class_names[pred_lbl]} ({conf:.1f}%)",
                fontsize=9,
                color="green" if tag == "Correct" else "red",
            )
            for c in range(3):
                axes[row_idx, c].axis("off")
    finally:
        gradcam.remove_hooks()

    plt.suptitle("Grad-CAM Explainability Grid (Correct & Failure Cases)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate_saved_model(config: Dict, model_path: Optional[str] = None, metadata_path: Optional[str] = None) -> Dict:
    paths_cfg = config["paths"]
    data_cfg = config["data"]

    ckpt_path = Path(model_path or paths_cfg["best_model_path"])
    meta_path = Path(metadata_path or paths_cfg["metadata_path"])
    artifacts_dir = Path(paths_cfg["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at '{ckpt_path}'. Run training first.")
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found at '{meta_path}'. Run training first.")

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    backbone = metadata["backbone"]
    class_names = metadata["class_names"]
    image_size = int(metadata["image_size"])
    dropout = float(metadata.get("dropout", 0.2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(backbone=backbone, num_classes=len(class_names), dropout=dropout, pretrained=False)
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)

    _, eval_tf = get_transforms(image_size, data_cfg["mean"], data_cfg["std"])
    test_ds = BloodCellDataset("test", data_cfg["root_dir"], image_size, eval_tf, download=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=int(data_cfg.get("num_workers", 0)))

    results = run_evaluation(model, test_loader, device, class_names)

    save_confusion_matrix(
        results["confusion_matrix"],
        class_names,
        artifacts_dir / "confusion_matrix.png",
        title=f"Test Confusion Matrix ({backbone})",
    )
    save_roc_curves(
        results["y_true"],
        results["y_prob"],
        class_names,
        artifacts_dir / "roc_curves.png",
    )
    save_gradcam_grid(
        model=model,
        backbone=backbone,
        dataset=test_ds,
        y_true=results["y_true"],
        y_pred=results["y_pred"],
        y_prob=results["y_prob"],
        class_names=class_names,
        mean=data_cfg["mean"],
        std=data_cfg["std"],
        device=device,
        out_path=artifacts_dir / "gradcam_grid.png",
        alpha=float(config["gradcam"]["default_alpha"]),
    )

    summary = {
        "backbone": backbone,
        "test_samples": len(test_ds),
        "test_accuracy": round(results["accuracy"], 4),
        "test_macro_f1": round(results["macro_f1"], 4),
        "test_macro_precision": round(results["macro_precision"], 4),
        "test_macro_recall": round(results["macro_recall"], 4),
        "test_roc_auc_ovr": round(results["roc_auc_ovr"], 4),
        "classification_report": results["classification_report"],
    }
    with open(artifacts_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nEvaluation complete for '{backbone}' on {len(test_ds)} test images:")
    print(f"  - Test Accuracy:        {results['accuracy']:.4f}")
    print(f"  - Test Macro F1:        {results['macro_f1']:.4f}")
    print(f"  - Test Macro Precision: {results['macro_precision']:.4f}")
    print(f"  - Test Macro Recall:    {results['macro_recall']:.4f}")
    print(f"  - Test ROC-AUC (OvR):   {results['roc_auc_ovr']:.4f}")
    print(f"Saved plots and report to '{artifacts_dir}/'.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate best trained blood cell classifier on test split.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument("--model", type=str, default=None, help="Optional override path to .pth weights.")
    args = parser.parse_args()

    config = load_config(args.config)
    evaluate_saved_model(config, model_path=args.model)


if __name__ == "__main__":
    main()
