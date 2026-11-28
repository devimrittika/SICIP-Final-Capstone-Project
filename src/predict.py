from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from src.gradcam import GradCAM, create_gradcam_visuals
from src.model import build_model, get_gradcam_target_layer


def load_inference_bundle(
    model_path: str = "models/best_model.pth",
    metadata_path: str = "models/model_metadata.json",
) -> Tuple[torch.nn.Module, Dict, torch.device]:
    """Load trained weights and model metadata for single-image inference."""
    meta_file = Path(metadata_path)
    ckpt_file = Path(model_path)
    if not meta_file.exists() or not ckpt_file.exists():
        raise FileNotFoundError(
            f"Missing model files ('{ckpt_file}', '{meta_file}'). Run training first."
        )

    with open(meta_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        backbone=metadata["backbone"],
        num_classes=len(metadata["class_names"]),
        dropout=float(metadata.get("dropout", 0.2)),
        pretrained=False,
    )
    model.load_state_dict(torch.load(ckpt_file, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model, metadata, device


def predict_with_gradcam(
    image: Image.Image,
    model: torch.nn.Module,
    metadata: Dict,
    device: torch.device,
    alpha: float = 0.45,
) -> Dict:
    """Run RGB preprocessing, Softmax inference, and Grad-CAM visualization on one PIL image."""
    image_size = int(metadata["image_size"])
    class_names: List[str] = metadata["class_names"]
    alpha = float(np.clip(alpha, 0.0, 1.0))

    rgb_pil = ImageOps.exif_transpose(image).convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    rgb_uint8 = np.array(rgb_pil, dtype=np.uint8)

    tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=metadata["mean"], std=metadata["std"]),
        ]
    )
    inp_tensor = tf(rgb_pil).unsqueeze(0).to(device)

    target_layer = get_gradcam_target_layer(model, metadata["backbone"])
    gradcam = GradCAM(model, target_layer)
    try:
        heatmap, pred_idx, probs = gradcam.generate(inp_tensor)
    finally:
        gradcam.remove_hooks()

    heatmap_rgb, overlay_rgb = create_gradcam_visuals(rgb_uint8, heatmap, alpha=alpha)
    prob_list = probs.numpy().tolist()
    sorted_indices = np.argsort(-probs.numpy()).tolist()

    return {
        "predicted_class": class_names[pred_idx],
        "confidence": float(prob_list[pred_idx]),
        "probabilities": {class_names[i]: float(prob_list[i]) for i in sorted_indices},
        "rgb_image": rgb_uint8,
        "heatmap_rgb": heatmap_rgb,
        "overlay_rgb": overlay_rgb,
    }


def save_prediction_figure(result: Dict, out_path: Path) -> None:
    """Save side-by-side Input, Grad-CAM Heatmap, and Overlay figure to disk."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    axes[0].imshow(result["rgb_image"])
    axes[0].set_title("Input Cell Image", fontsize=10)
    axes[1].imshow(result["heatmap_rgb"])
    axes[1].set_title("Grad-CAM Heatmap", fontsize=10)
    axes[2].imshow(result["overlay_rgb"])
    axes[2].set_title(
        f"Pred: {result['predicted_class']} ({result['confidence'] * 100:.1f}%)",
        fontsize=10,
        fontweight="bold",
    )
    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict blood cell class + Grad-CAM from an image.")
    parser.add_argument("--input", type=str, required=True, help="Path to input blood cell image.")
    parser.add_argument(
        "--output",
        type=str,
        default="artifacts/prediction_output.png",
        help="Where to save the Grad-CAM visualization PNG.",
    )
    parser.add_argument("--model", type=str, default="models/best_model.pth", help="Path to trained weights.")
    parser.add_argument("--metadata", type=str, default="models/model_metadata.json", help="Path to model metadata.")
    parser.add_argument("--alpha", type=float, default=0.45, help="Grad-CAM overlay opacity.")
    args = parser.parse_args()

    img_path = Path(args.input)
    if not img_path.exists():
        raise FileNotFoundError(f"Input image not found: '{img_path}'")

    model, metadata, device = load_inference_bundle(args.model, args.metadata)
    with Image.open(img_path) as img:
        result = predict_with_gradcam(img, model, metadata, device, alpha=args.alpha)

    save_prediction_figure(result, Path(args.output))

    print(f"\nPrediction for '{img_path}':")
    print(f"  Predicted Class: {result['predicted_class']}")
    print(f"  Confidence:      {result['confidence'] * 100:.2f}%")
    if result["confidence"] < 0.60:
        print("  Warning:         Low confidence (<60%). Verify image is a centered blood cell crop.")
    print("  Top-3 Probabilities:")
    for cls_name, prob in list(result["probabilities"].items())[:3]:
        print(f"    - {cls_name}: {prob * 100:.2f}%")
    print(f"Saved Grad-CAM visualization to '{args.output}'.")


if __name__ == "__main__":
    main()
