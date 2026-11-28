from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

# Ensure project root is on sys.path when launched via `streamlit run app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st
from PIL import Image

from src.predict import load_inference_bundle, predict_with_gradcam
from src.utils import load_config


CELL_DESCRIPTIONS = {
    "basophil": "Granulocyte with dark purple-blue cytoplasmic granules often obscuring a bilobed nucleus.",
    "eosinophil": "Granulocyte characterized by a bilobed nucleus and bright reddish-orange eosinophilic granules.",
    "erythroblast": "Nucleated red blood cell precursor with a dense, round central nucleus and basophilic cytoplasm.",
    "immature granulocytes": "Early myeloid precursors (promyelocytes, myelocytes, metamyelocytes) with large rounded or indented nuclei.",
    "lymphocyte": "Agranulocyte with a large, dense round-to-oval nucleus and a thin rim of pale blue cytoplasm.",
    "monocyte": "Largest mature leukocyte with a kidney- or horseshoe-shaped nucleus and abundant grayish-blue cytoplasm.",
    "neutrophil": "Most abundant leukocyte featuring a multi-lobed (3–5 lobes) segmented nucleus and fine neutral granules.",
    "platelet": "Small anucleate cytoplasmic fragments (thrombocytes) essential for blood clotting.",
}


st.set_page_config(
    page_title="Blood Cell XAI Classifier (Grad-CAM)",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource
def get_model_bundle():
    """Load and cache the trained model, metadata, and target compute device."""
    return load_inference_bundle(
        model_path=str(PROJECT_ROOT / "models" / "best_model.pth"),
        metadata_path=str(PROJECT_ROOT / "models" / "model_metadata.json"),
    )


@st.cache_data
def get_gradcam_defaults() -> Tuple[float, float]:
    """Read Grad-CAM slider defaults from config.yaml with safe fallbacks."""
    cfg_path = PROJECT_ROOT / "configs" / "config.yaml"
    if cfg_path.exists():
        cfg = load_config(str(cfg_path))
        g_cfg = cfg.get("gradcam", {})
        return float(g_cfg.get("default_alpha", 0.45)), float(g_cfg.get("low_confidence_threshold", 0.60))
    return 0.45, 0.60


def main() -> None:
    """Render the Streamlit Blood Cell XAI prediction and Grad-CAM interface."""
    st.title("🔬 Peripheral Blood Cell Classification with Transfer Learning & Grad-CAM")
    st.markdown(
        "Upload a microscopic peripheral blood cell image to classify it across **8 clinical cell types** "
        "and inspect **Grad-CAM** visual explanations highlighting the regions driving the prediction."
    )

    try:
        model, metadata, device = get_model_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python src/train.py --config configs/config.yaml` first to generate `models/best_model.pth`.")
        return

    # Sidebar: model telemetry, controls, and domain guide
    with st.sidebar:
        st.header("Model & Controls")
        st.markdown(f"**Backbone:** `{metadata['backbone']}`")
        st.markdown(f"**Input Resolution:** `{metadata['image_size']}×{metadata['image_size']}`")
        st.markdown(f"**Test Accuracy:** `{metadata.get('test_accuracy', 0) * 100:.2f}%`")
        st.markdown(f"**Test Macro-F1:** `{metadata.get('test_macro_f1', 0) * 100:.2f}%`")
        st.markdown(f"**Test ROC-AUC (OvR):** `{metadata.get('test_roc_auc_ovr', 0):.4f}`")

        st.divider()
        default_alpha, default_conf = get_gradcam_defaults()
        alpha = st.slider("Grad-CAM Overlay Opacity", min_value=0.15, max_value=0.80, value=default_alpha, step=0.05)
        conf_threshold = st.slider("Low-Confidence Warning Threshold", min_value=0.30, max_value=0.90, value=default_conf, step=0.05)

        st.divider()
        st.subheader("Supported Blood Cell Classes")
        for cls_name, desc in CELL_DESCRIPTIONS.items():
            st.markdown(f"- **{cls_name.title()}**: {desc}")

        st.divider()
        st.caption(
            "Tip: After running `python src/data_download.py`, sample test PNGs are saved locally under `data/samples/`."
        )

    uploaded_file = st.file_uploader(
        "Upload a blood cell microscopy image (.png, .jpg, .jpeg)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded_file is None:
        st.info("Upload a blood cell image above to view classification results, class probabilities, and Grad-CAM heatmaps.")
        return

    try:
        image = Image.open(uploaded_file)
        image.load()
    except Exception as exc:
        st.error(f"Could not read the uploaded image file: {exc}")
        return

    with st.spinner("Running transfer-learning inference and computing Grad-CAM..."):
        result = predict_with_gradcam(image, model, metadata, device, alpha=alpha)

    pred_class = result["predicted_class"]
    confidence = result["confidence"]

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Predicted Class", pred_class.title())
    col_m2.metric("Confidence", f"{confidence * 100:.2f}%")
    col_m3.metric("Inference Device", str(device).upper())

    if confidence < conf_threshold:
        st.warning(
            f"Low-confidence prediction ({confidence * 100:.1f}% < {conf_threshold * 100:.0f}%). "
            "Verify that the uploaded image is a centered single-cell peripheral blood smear crop."
        )

    st.subheader("Explainable AI (Grad-CAM) Visualization")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(result["rgb_image"], caption="1. Uploaded Cell (Resized 224×224)", use_container_width=True)
    with c2:
        st.image(result["heatmap_rgb"], caption="2. Grad-CAM Activation Map", use_container_width=True)
    with c3:
        st.image(result["overlay_rgb"], caption=f"3. Overlay ({pred_class.title()})", use_container_width=True)

    st.info(
        f"**Morphological Context ({pred_class.title()}):** {CELL_DESCRIPTIONS.get(pred_class, '')} "
        "Warm (red/yellow) regions in the Grad-CAM overlay indicate pixels with the highest positive gradient "
        "influence on the predicted class."
    )

    st.subheader("Class Probability Distribution")
    prob_df = pd.DataFrame(
        [
            {"Class": k.title(), "Probability (%)": round(v * 100.0, 2)}
            for k, v in result["probabilities"].items()
        ]
    )
    st.bar_chart(prob_df.set_index("Class"), horizontal=True)
    st.dataframe(prob_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
