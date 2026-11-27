from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
import yaml

from src.dataset import build_dataloaders
from src.evaluate import (
    run_evaluation,
    save_confusion_matrix,
    save_gradcam_grid,
    save_roc_curves,
)
from src.model import build_model, set_backbone_trainable


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    all_targets: List[int] = []
    all_preds: List[int] = []

    for batch_idx, (images, targets) in enumerate(tqdm(loader, desc="Train", leave=False)):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += float(loss.item()) * images.size(0)
        preds = torch.argmax(logits, dim=1)
        all_targets.extend(targets.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

    total_samples = max(len(all_targets), 1)
    epoch_loss = running_loss / total_samples
    epoch_acc = float(accuracy_score(all_targets, all_preds))
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> Tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    all_targets: List[int] = []
    all_preds: List[int] = []

    for batch_idx, (images, targets) in enumerate(tqdm(loader, desc="Val", leave=False)):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        loss = criterion(logits, targets)

        running_loss += float(loss.item()) * images.size(0)
        preds = torch.argmax(logits, dim=1)
        all_targets.extend(targets.cpu().numpy().tolist())
        all_preds.extend(preds.cpu().numpy().tolist())

    total_samples = max(len(all_targets), 1)
    epoch_loss = running_loss / total_samples
    epoch_acc = float(accuracy_score(all_targets, all_preds))
    epoch_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return epoch_loss, epoch_acc, epoch_f1


def save_training_curves(history: Dict[str, List[float]], out_path: Path, title: str) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
    axes[1].plot(epochs, history["val_acc"], marker="s", label="Val Accuracy")
    axes[1].plot(epochs, history["val_macro_f1"], marker="^", label="Val Macro-F1")
    axes[1].set_title("Accuracy & Macro-F1 Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_single_experiment(
    config: Dict,
    exp_cfg: Dict,
    config_path: str,
    max_batches: Optional[int] = None,
) -> Dict:
    seed = int(config["project"]["seed"])
    set_seed(seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(int(config["project"].get("cpu_threads", 4)))

    data_cfg = config["data"]
    paths_cfg = config["paths"]
    class_names = data_cfg["class_names"]
    num_classes = len(class_names)

    backbone = exp_cfg["backbone"]
    run_name = exp_cfg["run_name"]
    batch_size = int(exp_cfg["batch_size"])
    epochs = int(exp_cfg["epochs"])
    freeze_epochs = int(exp_cfg["freeze_epochs"])
    unfreeze_mode = exp_cfg.get("unfreeze_mode", "top_blocks")
    lr_head = float(exp_cfg["lr_head"])
    lr_finetune = float(exp_cfg["lr_finetune"])
    weight_decay = float(exp_cfg["weight_decay"])
    label_smoothing = float(exp_cfg.get("label_smoothing", 0.0))
    use_class_weights = bool(exp_cfg.get("use_class_weights", False))
    dropout = float(exp_cfg.get("dropout", 0.2))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Starting Run: {run_name} (backbone={backbone}, device={device}) ===")

    train_loader, val_loader, test_loader, class_weights = build_dataloaders(config, batch_size=batch_size)

    model = build_model(backbone=backbone, num_classes=num_classes, dropout=dropout, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if use_class_weights else None,
        label_smoothing=label_smoothing,
    )

    artifacts_dir = Path(paths_cfg["artifacts_dir"]) / run_name
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(paths_cfg["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    run_ckpt_path = artifacts_dir / "best_run_weights.pth"

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
    }

    best_val_f1 = -1.0
    best_epoch = 0

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow.log_params(
            {
                "backbone": backbone,
                "image_size": data_cfg["image_size"],
                "batch_size": batch_size,
                "epochs": epochs,
                "freeze_epochs": freeze_epochs,
                "unfreeze_mode": unfreeze_mode,
                "lr_head": lr_head,
                "lr_finetune": lr_finetune,
                "weight_decay": weight_decay,
                "label_smoothing": label_smoothing,
                "use_class_weights": use_class_weights,
                "dropout": dropout,
                "seed": seed,
                "device": str(device),
            }
        )

        # Stage 1: Frozen backbone (head warmup)
        set_backbone_trainable(model, backbone, mode="frozen")
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr_head,
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

        t0 = time.time()
        for epoch in range(1, epochs + 1):
            if epoch == freeze_epochs + 1 and freeze_epochs < epochs:
                print(f"[Epoch {epoch}] Fine-tuning backbone with mode='{unfreeze_mode}' (lr={lr_finetune})...")
                set_backbone_trainable(model, backbone, mode=unfreeze_mode)
                optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=lr_finetune,
                    weight_decay=weight_decay,
                )
                remaining = max(epochs - freeze_epochs, 1)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining)

            tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, max_batches=max_batches)
            va_loss, va_acc, va_f1 = validate_one_epoch(model, val_loader, criterion, device, max_batches=max_batches)
            scheduler.step()

            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_acc)
            history["val_loss"].append(va_loss)
            history["val_acc"].append(va_acc)
            history["val_macro_f1"].append(va_f1)

            mlflow.log_metrics(
                {
                    "train_loss": tr_loss,
                    "train_acc": tr_acc,
                    "val_loss": va_loss,
                    "val_acc": va_acc,
                    "val_macro_f1": va_f1,
                },
                step=epoch,
            )
            print(
                f"Epoch {epoch}/{epochs} | "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_macro_f1={va_f1:.4f}"
            )

            if va_f1 > best_val_f1:
                best_val_f1 = va_f1
                best_epoch = epoch
                torch.save(model.state_dict(), run_ckpt_path)

        train_minutes = (time.time() - t0) / 60.0
        mlflow.log_metrics({"best_val_macro_f1": best_val_f1, "best_epoch": best_epoch, "train_minutes": train_minutes})

        # Evaluate best checkpoint of this run on the held-out test set
        model.load_state_dict(torch.load(run_ckpt_path, map_location=device, weights_only=True))
        test_results = run_evaluation(model, test_loader, device, class_names)

        mlflow.log_metrics(
            {
                "test_accuracy": test_results["accuracy"],
                "test_macro_f1": test_results["macro_f1"],
                "test_macro_precision": test_results["macro_precision"],
                "test_macro_recall": test_results["macro_recall"],
                "test_roc_auc_ovr": test_results["roc_auc_ovr"],
            }
        )

        # Save plots and reports locally & log to MLflow
        curves_path = artifacts_dir / "training_curves.png"
        cm_path = artifacts_dir / "confusion_matrix.png"
        roc_path = artifacts_dir / "roc_curves.png"
        gradcam_path = artifacts_dir / "gradcam_grid.png"
        report_path = artifacts_dir / "classification_report.json"

        save_training_curves(history, curves_path, title=f"Training History ({run_name})")
        save_confusion_matrix(test_results["confusion_matrix"], class_names, cm_path, title=f"Confusion Matrix ({run_name})")
        save_roc_curves(test_results["y_true"], test_results["y_prob"], class_names, roc_path)
        save_gradcam_grid(
            model=model,
            backbone=backbone,
            dataset=test_loader.dataset,
            y_true=test_results["y_true"],
            y_pred=test_results["y_pred"],
            y_prob=test_results["y_prob"],
            class_names=class_names,
            mean=data_cfg["mean"],
            std=data_cfg["std"],
            device=device,
            out_path=gradcam_path,
            alpha=float(config["gradcam"]["default_alpha"]),
        )
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "run_name": run_name,
                    "backbone": backbone,
                    "test_accuracy": test_results["accuracy"],
                    "test_macro_f1": test_results["macro_f1"],
                    "test_roc_auc_ovr": test_results["roc_auc_ovr"],
                    "classification_report": test_results["classification_report"],
                },
                f,
                indent=2,
            )

        mlflow.log_artifact(config_path)
        mlflow.log_artifact(str(curves_path))
        mlflow.log_artifact(str(cm_path))
        mlflow.log_artifact(str(roc_path))
        mlflow.log_artifact(str(gradcam_path))
        mlflow.log_artifact(str(report_path))

        # Log compact weights into MLflow ONLY if < 30 MB to keep GitHub mlruns/ light
        ckpt_size_mb = run_ckpt_path.stat().st_size / (1024 * 1024)
        if ckpt_size_mb < 30.0:
            mlflow.log_artifact(str(run_ckpt_path), artifact_path="model")

        print(
            f"Run '{run_name}' finished in {train_minutes:.2f} min | "
            f"test_acc={test_results['accuracy']:.4f} | "
            f"test_macro_f1={test_results['macro_f1']:.4f} | "
            f"test_roc_auc={test_results['roc_auc_ovr']:.4f} | "
            f"ckpt_size={ckpt_size_mb:.1f} MB"
        )

        return {
            "run_id": active_run.info.run_id,
            "run_name": run_name,
            "backbone": backbone,
            "dropout": dropout,
            "best_val_macro_f1": best_val_f1,
            "test_accuracy": test_results["accuracy"],
            "test_macro_f1": test_results["macro_f1"],
            "test_roc_auc_ovr": test_results["roc_auc_ovr"],
            "ckpt_path": str(run_ckpt_path),
        }


def promote_best_model(config: Dict, run_summaries: List[Dict]) -> None:
    best = max(run_summaries, key=lambda r: r["test_macro_f1"])
    best_model_path = Path(config["paths"]["best_model_path"])
    metadata_path = Path(config["paths"]["metadata_path"])
    best_model_path.parent.mkdir(parents=True, exist_ok=True)

    best_model_path.write_bytes(Path(best["ckpt_path"]).read_bytes())

    metadata = {
        "run_id": best["run_id"],
        "run_name": best["run_name"],
        "backbone": best["backbone"],
        "dropout": best["dropout"],
        "image_size": int(config["data"]["image_size"]),
        "class_names": config["data"]["class_names"],
        "mean": config["data"]["mean"],
        "std": config["data"]["std"],
        "val_macro_f1": round(best["best_val_macro_f1"], 4),
        "test_accuracy": round(best["test_accuracy"], 4),
        "test_macro_f1": round(best["test_macro_f1"], 4),
        "test_roc_auc_ovr": round(best["test_roc_auc_ovr"], 4),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"\nPromoted '{best['run_name']}' ({best['backbone']}) to '{best_model_path}' "
        f"[test_acc={best['test_accuracy']:.4f}, test_macro_f1={best['test_macro_f1']:.4f}]."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train blood cell transfer learning models with MLflow tracking.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--all-experiments",
        action="store_true",
        help="Run all comparative experiments defined under 'experiments' in config.yaml.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional cap on batches per epoch for quick smoke testing.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    exp_list = config["experiments"] if args.all_experiments else [config["training"]]

    summaries = []
    for exp_cfg in exp_list:
        summary = run_single_experiment(config, exp_cfg, args.config, max_batches=args.max_batches)
        summaries.append(summary)

    promote_best_model(config, summaries)


if __name__ == "__main__":
    main()
