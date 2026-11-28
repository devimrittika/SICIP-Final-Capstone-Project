from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import nbformat
import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import BloodCellDataset, compute_class_weights, get_transforms
from src.evaluate import denormalize_image, run_evaluation, save_confusion_matrix, save_roc_curves
from src.gradcam import GradCAM, create_gradcam_visuals
from src.model import SUPPORTED_BACKBONES, build_model, get_gradcam_target_layer, set_backbone_trainable
from src.predict import load_inference_bundle, predict_with_gradcam, save_prediction_figure
from src.train import save_training_curves, train_one_epoch, validate_one_epoch
from src.utils import load_config, set_seed


# ---------------------------------------------------------------------------
# UNIT TESTS: Configuration, Repository Policy & Guideline Compliance
# ---------------------------------------------------------------------------


def test_required_project_structure_and_guideline_files() -> None:
    required_files = [
        "README.md",
        "final_report.md",
        "requirements.txt",
        ".gitignore",
        ".dockerignore",
        "Dockerfile",
        "configs/config.yaml",
        "src/data_download.py",
        "src/dataset.py",
        "src/model.py",
        "src/gradcam.py",
        "src/train.py",
        "src/evaluate.py",
        "src/predict.py",
        "src/utils.py",
        "app/app.py",
        "notebooks/exploration.ipynb",
        "models/best_model.pth",
        "models/model_metadata.json",
        "models/.gitkeep",
        "data/.gitkeep",
        "artifacts/.gitkeep",
        "screenshots/mlflow_runs.png",
        "screenshots/training_result.png",
        "screenshots/docker_app_running.png",
        "screenshots/demo_output.png",
    ]
    for rel in required_files:
        assert (PROJECT_ROOT / rel).exists(), f"Missing guideline-required file: {rel}"


def test_gitignore_policy() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/*" in gitignore
    assert "!data/.gitkeep" in gitignore
    assert "__pycache__/" in gitignore
    # mlruns/ MUST NOT be ignored per Core Requirement #3 & GitHub Policy
    uncommented = [line.strip() for line in gitignore.splitlines() if line.strip() and not line.strip().startswith("#")]
    assert not any("mlruns" in line for line in uncommented), "mlruns/ must NOT be ignored in .gitignore!"


def test_readme_contains_all_mandatory_sections() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8").lower()
    expected_keywords = [
        "medical image analysis",
        "bloodmnist",
        "python src/data_download.py",
        "python src/train.py",
        "mlflow ui",
        "course techniques",
        "evaluation",
        "docker build",
        "docker run",
        "screenshots/mlflow_runs.png",
        "screenshots/docker_app_running.png",
        "screenshots/demo_output.png",
        "limitations",
        "sicip_template_final_report.docx",
    ]
    for kw in expected_keywords:
        assert kw in readme, f"README.md missing mandatory guideline topic/command: {kw}"


def test_config_yaml_validity() -> None:
    cfg = load_config(str(PROJECT_ROOT / "configs/config.yaml"))

    assert cfg["data"]["dataset_name"] == "bloodmnist"
    assert cfg["data"]["image_size"] == 224
    assert cfg["data"]["num_classes"] == 8
    assert len(cfg["data"]["class_names"]) == 8
    assert len(cfg["experiments"]) >= 2, "Guidelines require at least 2 MLflow runs with different settings."


# ---------------------------------------------------------------------------
# UNIT TESTS: Preprocessing, Weights, Models, Grad-CAM, Determinism
# ---------------------------------------------------------------------------


def test_compute_class_weights_invariants() -> None:
    labels = np.array([0, 0, 0, 0, 1, 2])
    weights = compute_class_weights(labels, num_classes=4)  # class 3 has 0 samples -> clamped to 1
    assert weights.shape == (4,)
    assert torch.all(weights > 0)
    assert pytest.approx(float(weights.mean()), rel=1e-5) == 1.0
    assert weights[1] > weights[0]


def test_transforms_and_denormalize_roundtrip() -> None:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf, eval_tf = get_transforms(224, mean, std)

    sample = Image.new("RGB", (180, 180), color=(120, 90, 160))
    t_eval = eval_tf(sample)
    t_train = train_tf(sample)
    assert t_eval.shape == (3, 224, 224)
    assert t_train.shape == (3, 224, 224)

    recovered = denormalize_image(t_eval, mean, std)
    assert recovered.dtype == np.uint8
    assert recovered.shape == (224, 224, 3)
    # Center pixel should stay close to original RGB (120, 90, 160)
    assert np.all(np.abs(recovered[112, 112].astype(int) - np.array([120, 90, 160])) <= 2)


@pytest.mark.parametrize("backbone", SUPPORTED_BACKBONES)
def test_build_model_and_trainability_modes(backbone: str) -> None:
    model = build_model(backbone, num_classes=8, dropout=0.2, pretrained=False)
    total = sum(p.numel() for p in model.parameters())

    set_backbone_trainable(model, backbone, mode="frozen")
    frozen_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    set_backbone_trainable(model, backbone, mode="top_blocks")
    top_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    set_backbone_trainable(model, backbone, mode="full")
    full_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    assert 0 < frozen_trainable < top_trainable < full_trainable == total

    x = torch.randn(2, 3, 224, 224)
    logits = model(x)
    assert logits.shape == (2, 8)


def test_invalid_backbone_and_mode_raise() -> None:
    with pytest.raises(ValueError):
        build_model("unknown_net", pretrained=False)
    model = build_model("resnet18", pretrained=False)
    with pytest.raises(ValueError):
        set_backbone_trainable(model, "resnet18", mode="invalid_mode")


@pytest.mark.parametrize("backbone", SUPPORTED_BACKBONES)
def test_gradcam_works_even_when_backbone_frozen(backbone: str) -> None:
    model = build_model(backbone, num_classes=8, pretrained=False)
    set_backbone_trainable(model, backbone, mode="frozen")
    target_layer = get_gradcam_target_layer(model, backbone)

    cam = GradCAM(model, target_layer)
    try:
        x = torch.randn(1, 3, 224, 224)
        heatmap, pred_cls, probs = cam.generate(x)
    finally:
        cam.remove_hooks()

    assert heatmap.shape == (224, 224)
    assert heatmap.dtype == np.float32
    assert 0.0 <= float(heatmap.min()) <= float(heatmap.max()) <= 1.0
    assert 0 <= pred_cls < 8
    assert probs.shape == (8,)
    assert pytest.approx(float(probs.sum()), rel=1e-4) == 1.0

    rgb = np.full((224, 224, 3), 128, dtype=np.uint8)
    heatmap_rgb, overlay = create_gradcam_visuals(rgb, heatmap, alpha=1.5)  # tests alpha clamping
    assert heatmap_rgb.shape == (224, 224, 3) and heatmap_rgb.dtype == np.uint8
    assert overlay.shape == (224, 224, 3) and overlay.dtype == np.uint8


def test_seed_determinism() -> None:
    set_seed(42)
    a = torch.randn(4, 4)
    set_seed(42)
    b = torch.randn(4, 4)
    assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# INTEGRATION TESTS: Training Loop, Evaluation, Predict, MLflow, Dataset
# ---------------------------------------------------------------------------


def test_synthetic_train_eval_and_plots_integration(tmp_path: Path) -> None:
    set_seed(42)
    device = torch.device("cpu")
    model = build_model("resnet18", num_classes=8, pretrained=False).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    x = torch.randn(16, 3, 224, 224)
    y = torch.tensor([i % 8 for i in range(16)], dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)

    tr_loss, tr_acc = train_one_epoch(model, loader, criterion, optimizer, device)
    va_loss, va_acc, va_f1 = validate_one_epoch(model, loader, criterion, device)
    assert np.isfinite(tr_loss) and 0.0 <= tr_acc <= 1.0
    assert np.isfinite(va_loss) and 0.0 <= va_acc <= 1.0 and 0.0 <= va_f1 <= 1.0

    class_names = [f"cls_{i}" for i in range(8)]
    eval_res = run_evaluation(model, loader, device, class_names)
    assert eval_res["confusion_matrix"].shape == (8, 8)
    assert 0.0 <= eval_res["roc_auc_ovr"] <= 1.0

    curves_p = tmp_path / "curves.png"
    cm_p = tmp_path / "cm.png"
    roc_p = tmp_path / "roc.png"
    save_training_curves(
        {"train_loss": [tr_loss], "val_loss": [va_loss], "train_acc": [tr_acc], "val_acc": [va_acc], "val_macro_f1": [va_f1]},
        curves_p,
        "Test",
    )
    save_confusion_matrix(eval_res["confusion_matrix"], class_names, cm_p)
    save_roc_curves(eval_res["y_true"], eval_res["y_prob"], class_names, roc_p)
    assert curves_p.exists() and cm_p.exists() and roc_p.exists()


def test_predict_supports_grayscale_and_rgba_inputs(tmp_path: Path) -> None:
    model, metadata, device = load_inference_bundle(
        str(PROJECT_ROOT / "models/best_model.pth"),
        str(PROJECT_ROOT / "models/model_metadata.json"),
    )
    for mode in ("RGB", "RGBA", "L"):
        img = Image.new(mode, (160, 200))
        res = predict_with_gradcam(img, model, metadata, device, alpha=0.45)
        assert res["predicted_class"] in metadata["class_names"]
        assert pytest.approx(sum(res["probabilities"].values()), rel=1e-4) == 1.0
        assert res["overlay_rgb"].shape == (224, 224, 3)

    out_fig = tmp_path / "pred_fig.png"
    save_prediction_figure(res, out_fig)
    assert out_fig.exists() and out_fig.stat().st_size > 0


def test_real_dataset_splits_and_sample_isolation() -> None:
    npz_path = PROJECT_ROOT / "data/raw/bloodmnist_224.npz"
    if not npz_path.exists():
        pytest.skip("bloodmnist_224.npz not present locally")

    with open(PROJECT_ROOT / "configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    _, eval_tf = get_transforms(224, cfg["data"]["mean"], cfg["data"]["std"])
    train_ds = BloodCellDataset("train", str(PROJECT_ROOT / "data/raw"), 224, eval_tf, download=False)
    val_ds = BloodCellDataset("val", str(PROJECT_ROOT / "data/raw"), 224, eval_tf, download=False)
    test_ds = BloodCellDataset("test", str(PROJECT_ROOT / "data/raw"), 224, eval_tf, download=False)

    assert len(train_ds) == 11959
    assert len(val_ds) == 1712
    assert len(test_ds) == 3421

    samples = sorted((PROJECT_ROOT / "data/samples").glob("*.png"))
    assert len(samples) == 24

    with np.load(npz_path) as npz:
        test_imgs = npz["test_images"]
        train_imgs = npz["train_images"]
        val_imgs = npz["val_images"]

    test_hashes = {img.tobytes() for img in test_imgs}
    train_hashes = {img.tobytes() for img in train_imgs}
    val_hashes = {img.tobytes() for img in val_imgs}

    for sample_path in samples:
        b = np.array(Image.open(sample_path).convert("RGB")).tobytes()
        assert b in test_hashes, f"{sample_path.name} missing from test split"
        assert b not in train_hashes and b not in val_hashes, f"{sample_path.name} leaked from train/val!"


def test_best_model_predicts_all_8_sample_classes_accurately() -> None:
    samples_dir = PROJECT_ROOT / "data/samples"
    if not samples_dir.exists() or len(list(samples_dir.glob("*.png"))) == 0:
        pytest.skip("data/samples/*.png not generated locally")

    model, metadata, device = load_inference_bundle(
        str(PROJECT_ROOT / "models/best_model.pth"),
        str(PROJECT_ROOT / "models/model_metadata.json"),
    )

    class_checks = {
        "basophil": "basophil_01.png",
        "eosinophil": "eosinophil_01.png",
        "erythroblast": "erythroblast_01.png",
        "immature granulocytes": "immature_granulocytes(myelocytes,_metamyelocytes_and_promyelocytes)_01.png",
        "lymphocyte": "lymphocyte_01.png",
        "monocyte": "monocyte_01.png",
        "neutrophil": "neutrophil_01.png",
        "platelet": "platelet_01.png",
    }
    correct = 0
    for expected_cls, filename in class_checks.items():
        with Image.open(samples_dir / filename) as img:
            res = predict_with_gradcam(img, model, metadata, device)
        if res["predicted_class"] == expected_cls:
            correct += 1
        assert res["confidence"] > 0.50
    assert correct >= 7, f"Expected >=7/8 sample classes predicted accurately, got {correct}/8"


def test_mlruns_committed_and_repo_hygiene() -> None:
    import mlflow

    mlflow.set_tracking_uri(f"file:{(PROJECT_ROOT / 'mlruns').as_posix()}")
    runs = mlflow.search_runs(experiment_names=["Blood_Cell_Transfer_Learning"])
    assert len(runs) >= 3
    assert set(runs["status"]) == {"FINISHED"}

    tracked_data = subprocess.check_output(
        ["git", "ls-files", "data/", "artifacts/"], cwd=PROJECT_ROOT, text=True
    ).splitlines()
    assert sorted(tracked_data) == ["artifacts/.gitkeep", "data/.gitkeep"]

    tracked_all = subprocess.check_output(["git", "ls-files"], cwd=PROJECT_ROOT, text=True).splitlines()
    for rel in tracked_all:
        size_mb = (PROJECT_ROOT / rel).stat().st_size / (1024 * 1024)
        assert size_mb < 50.0, f"Tracked file '{rel}' exceeds 50 MB ({size_mb:.1f} MB)"


# ---------------------------------------------------------------------------
# END-TO-END TESTS: CLI Execution & Notebook Validation
# ---------------------------------------------------------------------------


def test_e2e_cli_predict_and_notebook_syntax(tmp_path: Path) -> None:
    sample_img = PROJECT_ROOT / "data/samples/eosinophil_01.png"
    if not sample_img.exists():
        pytest.skip("Sample test image not present")

    out_png = tmp_path / "e2e_cli_out.png"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "src/predict.py"),
            "--input",
            str(sample_img),
            "--output",
            str(out_png),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Predicted Class: eosinophil" in proc.stdout
    assert out_png.exists() and out_png.stat().st_size > 1000

    nb = nbformat.read(PROJECT_ROOT / "notebooks/exploration.ipynb", as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 4
    for cell in code_cells:
        ast.parse(cell.source)


def test_e2e_all_cli_entrypoints_and_isolated_train(tmp_path: Path) -> None:
    # Verify --help works on every CLI script via literal `python src/<script>.py`
    for script in ("src/data_download.py", "src/train.py", "src/evaluate.py", "src/predict.py"):
        res = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / script), "--help"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "usage:" in res.stdout.lower()

    # Run isolated 1-epoch/1-batch CLI training + evaluation only if data is cached locally
    if not (PROJECT_ROOT / "data/raw/bloodmnist_224.npz").exists():
        pytest.skip("bloodmnist_224.npz not cached locally")

    with open(PROJECT_ROOT / "configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["mlflow"]["tracking_uri"] = f"file:{(tmp_path / 'mlruns').as_posix()}"
    cfg["paths"]["models_dir"] = str(tmp_path / "models")
    cfg["paths"]["best_model_path"] = str(tmp_path / "models/best_model.pth")
    cfg["paths"]["metadata_path"] = str(tmp_path / "models/model_metadata.json")
    cfg["paths"]["artifacts_dir"] = str(tmp_path / "artifacts")
    cfg["training"]["backbone"] = "mobilenet_v3_large"
    cfg["training"]["run_name"] = "pytest_e2e_smoke"
    cfg["training"]["epochs"] = 1
    cfg["training"]["freeze_epochs"] = 1

    tmp_cfg = tmp_path / "tmp_config.yaml"
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    train_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "src/train.py"), "--config", str(tmp_cfg), "--max-batches", "1"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Promoted 'pytest_e2e_smoke'" in train_proc.stdout
    assert (tmp_path / "models/best_model.pth").exists()
    assert (tmp_path / "models/model_metadata.json").exists()
    assert (tmp_path / "mlruns").exists()

    eval_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "src/evaluate.py"), "--config", str(tmp_cfg)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Evaluation complete for 'mobilenet_v3_large'" in eval_proc.stdout
    assert (tmp_path / "artifacts/confusion_matrix.png").exists()
    assert (tmp_path / "artifacts/roc_curves.png").exists()
    assert (tmp_path / "artifacts/gradcam_grid.png").exists()
    assert (tmp_path / "artifacts/classification_report.json").exists()
