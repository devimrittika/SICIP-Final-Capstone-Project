# Multi-Class Peripheral Blood Cell Classification Using Transfer Learning and Explainable AI (Grad-CAM)

> **Program:** Skills for Industry Competitiveness and Innovation Program (SICIP) — BRAC University  
> **Project Domain:** Medical Image Analysis with Deep Learning  
> **Best Model:** `EfficientNet-B0` (Two-Stage Top-Block Fine-Tuning + Class Weights + Label Smoothing)  
> **Held-Out Test Performance (`3,421` images):** **97.43% Accuracy** | **97.45% Macro-F1** | **0.9987 Macro ROC-AUC (OvR)**

---

## 1. Project Overview

Manual microscopic examination of peripheral blood smears is time-consuming, prone to inter-observer variability, and requires trained hematologists to distinguish subtle morphological differences across leukocyte and precursor cell types.

This project implements a reproducible, end-to-end deep learning pipeline for **8-class peripheral blood cell classification** using **ImageNet-pretrained Transfer Learning**, **MLflow experiment tracking**, **Grad-CAM visual explainability**, and a **Dockerized Streamlit prediction application**:

- **Input:** A microscopic peripheral blood cell image (`.png`, `.jpg`, `.jpeg`), automatically resized and normalized to `224×224` RGB.
- **Output:**
  1. Predicted blood cell class among 8 clinical categories and calibrated confidence score (with an automatic `< 60%` low-confidence warning).
  2. Sorted probability distribution across all 8 classes.
  3. **Grad-CAM** heatmap and blended overlay highlighting the exact morphological structures (nuclei lobes, cytoplasmic granules, cell boundaries) driving the model's decision.

---

## 2. Dataset

- **Dataset Name:** **BloodMNIST** (from [MedMNIST v2](https://medmnist.com/), hosted on [Zenodo Record 10519652](https://zenodo.org/records/10519652)), standardized from the Barcelona Peripheral Blood Cell (PBC) dataset by Acevedo et al. ([Mendeley Data DOI: `10.17632/snkd93bnjr.1`](https://data.mendeley.com/datasets/snkd93bnjr/1)).
- **Total Samples:** **17,092** RGB microscopic images at **`224×224`** resolution across **8 classes** using the official leakage-free splits:
  - **Train:** `11,959` images
  - **Validation:** `1,712` images
  - **Test:** `3,421` images
- **Download Method:** Automatically fetched via the `medmnist` Python API into the gitignored `data/raw/` directory (with MD5 checksum verification and zero API keys required). Local demo test PNGs are exported to `data/samples/`.
- **Why It Fits the Task:** `BloodMNIST (224×224)` provides clinically realistic, expert-annotated single-cell microscopy images at native ImageNet backbone resolution (`224×224`), enabling sharp spatial Grad-CAM explanations without upscaling distortion, while exposing realistic class imbalance (`2.74×` ratio between `neutrophil` and `lymphocyte`) that motivates class-weighted loss and Macro-F1 evaluation.

### Class Distribution (`17,092` Total Images)

| Class Index | Blood Cell Type | Train | Val | Test | Total | Train Share |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | `basophil` | 852 | 122 | 244 | 1,218 | 7.12% |
| 1 | `eosinophil` | 2,181 | 312 | 624 | 3,117 | 18.24% |
| 2 | `erythroblast` | 1,085 | 155 | 311 | 1,551 | 9.07% |
| 3 | `immature granulocytes` | 2,026 | 290 | 579 | 2,895 | 16.94% |
| 4 | `lymphocyte` | 849 | 122 | 243 | 1,214 | 7.10% |
| 5 | `monocyte` | 993 | 143 | 284 | 1,420 | 8.30% |
| 6 | `neutrophil` | 2,330 | 333 | 666 | 3,329 | 19.48% |
| 7 | `platelet` | 1,643 | 235 | 470 | 2,348 | 13.74% |

---

## 3. Repository Structure

```text
final-project/
├── README.md
├── final_report.md
├── SICIP_Mrittika_Devi_Mati_100012928.pdf
├── requirements.txt
├── .gitignore                 # Ignores data/, artifacts/, cache; keeps mlruns/
├── .dockerignore
├── Dockerfile
├── configs/
│   └── config.yaml
├── src/
│   ├── __init__.py
│   ├── data_download.py       # Auto-downloads BloodMNIST 224 into data/ & exports samples
│   ├── dataset.py             # PyTorch Dataset, augmentations, class weights
│   ├── model.py               # Transfer learning backbones & partial unfreezing
│   ├── gradcam.py             # Hook-based Grad-CAM & overlay generation
│   ├── train.py               # Training loop & MLflow experiment logging
│   ├── evaluate.py            # Test-set metrics, confusion matrix, ROC, Grad-CAM grid
│   ├── predict.py             # CLI single-image inference + Grad-CAM output
│   └── utils.py               # Shared YAML config loader and deterministic seed helper
├── app/
│   └── app.py                 # Streamlit upload UI with Grad-CAM & probability chart
├── notebooks/
│   └── exploration.ipynb      # Exploratory data analysis (class balance & sample grid)
├── tests/
│   └── test_project.py        # 23 unit, integration, and isolated CLI E2E tests (pytest)
├── mlruns/                    # Committed MLflow experiment tracking evidence
├── screenshots/               # MLflow, evaluation, Docker, and UI screenshots
├── models/
│   ├── .gitkeep
│   ├── best_model.pth         # Compact EfficientNet-B0 state_dict (15.61 MB)
│   └── model_metadata.json
├── data/
│   └── .gitkeep               # Populated locally by src/data_download.py (gitignored)
└── artifacts/
    └── .gitkeep               # Populated locally by training/evaluation (gitignored)
```

---

## 4. Setup & Environment

- **Tested Python Version:** `Python 3.9.13` (compatible with Python 3.9–3.11)
- **Hardware Tested:** Local 4-core CPU (`torch 2.8.0+cpu`)

```bash
# 1. Clone the repository
git clone https://github.com/devimrittika/SICIP-Final-Capstone-Project.git
cd SICIP-Final-Capstone-Project

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 5. Data Fetching

No dataset is committed to the repository. Run the script below to automatically download `BloodMNIST` (`224×224`) into `data/raw/` and export 24 representative test images (3 per class) into `data/samples/` for CLI and UI testing:

```bash
python src/data_download.py
```

---

## 6. Training & Hyperparameters

All hyperparameters, augmentation settings, and experiment definitions live in [`configs/config.yaml`](configs/config.yaml).

### Commands

```bash
# Train the best single configuration (EfficientNet-B0 weighted fine-tuning)
python src/train.py --config configs/config.yaml

# Or run all 3 comparative MLflow experiments sequentially
python src/train.py --config configs/config.yaml --all-experiments
```

### Important Hyperparameters (`configs/config.yaml`)

| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| `backbone` | `efficientnet_b0` | Lightweight ImageNet-pretrained CNN (`~4.0M` params, `15.61 MB` checkpoint) |
| `image_size` | `224` | Native ImageNet input resolution for crisp `7×7` Grad-CAM spatial maps |
| `batch_size` | `64` | Balanced CPU memory footprint and throughput |
| `epochs` / `freeze_epochs` | `4` / `1` | Stage 1 (Epoch 1): frozen backbone head warmup; Stage 2 (Epochs 2–4): top-block fine-tuning |
| `unfreeze_mode` | `top_blocks` | Unfreezes final semantic conv blocks (`features[-2:]`) + classifier head, cutting CPU backward FLOPs while adapting cell morphology features |
| `lr_head` / `lr_finetune` | `0.001` / `0.0005` | Higher LR for randomly initialized linear head; lower LR with `CosineAnnealingLR` for fine-tuning |
| `use_class_weights` | `true` | Inverse-frequency normalized class weights in `CrossEntropyLoss` to counter class imbalance |
| `label_smoothing` | `0.05` | Regularizes overconfident logits and improves probability calibration |
| `weight_decay` / `dropout` | `0.0001` / `0.2` | AdamW L2 regularization + classifier dropout to prevent overfitting |

---

## 7. MLflow Experiment Tracking

Every training run logs parameters, per-epoch metrics (`train_loss`, `train_acc`, `val_loss`, `val_acc`, `val_macro_f1`), final test metrics (`test_accuracy`, `test_macro_f1`, `test_macro_precision`, `test_macro_recall`, `test_roc_auc_ovr`), configuration YAML, training curves, confusion matrix, ROC curves, Grad-CAM grids, and compact weights to `mlruns/`.

### Launch the MLflow UI

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

Then open `http://localhost:5000` and select experiment **`Blood_Cell_Transfer_Learning`**.

### Experiment Comparison Summary (3 Runs)

| Run Name | Backbone | Strategy | Class Weights & Smoothing | Best Val Macro-F1 | Test Accuracy | Test Macro-F1 | Test ROC-AUC (OvR) | Train Time (CPU) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `run1_resnet18_frozen_baseline` | `resnet18` | 2 epochs frozen head | No / `0.0` | 0.8532 | 86.88% | 0.8455 | 0.9897 | 52.49 min |
| `run2_mobilenetv3_large_finetune` | `mobilenet_v3_large` | 1 frozen + 2 `top_blocks` | No / `0.0` | **0.9779** | 96.93% | 0.9671 | **0.9988** | 47.04 min |
| `run3_efficientnet_b0_weighted_finetune` | `efficientnet_b0` | 1 frozen + 3 `top_blocks` | **Yes / `0.05`** | 0.9727 | **97.43%** | **0.9745** | 0.9987 | 75.17 min |

### MLflow Tracking Screenshots

![MLflow Runs Table](screenshots/mlflow_runs.png)

![MLflow Metric Comparison Charts](screenshots/mlflow_charts.png)

---

## 8. Course Techniques Used

| Course Technique | Implementation & Location |
| :--- | :--- |
| **Exploratory Data Analysis (EDA)** | Split distribution, class imbalance quantification, sample grid, and RGB channel checks in [`notebooks/exploration.ipynb`](notebooks/exploration.ipynb) |
| **Data Preprocessing & Domain Augmentation** | ImageNet normalization plus rotation-invariant microscopy augmentations (`RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation(15)`, `ColorJitter`) in [`src/dataset.py`](src/dataset.py) |
| **Transfer Learning & Two-Stage Fine-Tuning** | Pretrained `ResNet18`, `MobileNetV3-Large`, `EfficientNet-B0`, and `DenseNet121` with head warmup followed by `top_blocks` unfreezing in [`src/model.py`](src/model.py) |
| **Imbalanced Learning & Regularization** | Inverse-frequency class weighting, label smoothing (`0.05`), dropout (`0.2`), AdamW, and `CosineAnnealingLR` in [`src/dataset.py`](src/dataset.py) and [`src/train.py`](src/train.py) |
| **MLflow Experiment Tracking** | Multi-run hyperparameter, metric, plot, and artifact tracking under `Blood_Cell_Transfer_Learning` in [`src/train.py`](src/train.py) and [`mlruns/`](mlruns/) |
| **Comprehensive Multi-Class Evaluation** | Accuracy, Macro-F1, Macro Precision/Recall, One-vs-Rest ROC-AUC, confusion matrix, and per-class classification report in [`src/evaluate.py`](src/evaluate.py) |
| **Explainable AI (Grad-CAM)** | Forward/backward hook-based Grad-CAM heatmap and blended overlay visualization (including failure-case inspection) in [`src/gradcam.py`](src/gradcam.py) |
| **Interactive UI & CLI Inference** | Streamlit web upload app in [`app/app.py`](app/app.py) and CLI prediction tool in [`src/predict.py`](src/predict.py) |
| **Containerized Serving (Docker)** | Reproducible CPU-optimized container image serving Streamlit on port `8501` via [`Dockerfile`](Dockerfile) |
| **Reproducible Project Structure** | Config-driven pipeline (`configs/config.yaml`), seeded runs, `.gitignore` excluding raw data while preserving `mlruns/` |

---

## 9. Evaluation & Explainability Results

Run standalone test evaluation on the saved winning checkpoint (`models/best_model.pth`):

```bash
python src/evaluate.py
```

### Overall Held-Out Test Metrics (`3,421` Images — `EfficientNet-B0`)

- **Test Accuracy:** `97.43%`
- **Test Macro-F1:** `97.45%`
- **Test Macro Precision:** `97.25%`
- **Test Macro Recall:** `97.68%`
- **Test Macro ROC-AUC (OvR):** `0.9987`

### Per-Class Performance

| Blood Cell Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | ---: |
| `basophil` | 0.9237 | 0.9918 | 0.9565 | 244 |
| `eosinophil` | 0.9984 | 0.9984 | 0.9984 | 624 |
| `erythroblast` | 0.9967 | 0.9678 | 0.9821 | 311 |
| `immature granulocytes` | 0.9408 | 0.9326 | 0.9367 | 579 |
| `lymphocyte` | 0.9758 | 0.9959 | 0.9857 | 243 |
| `monocyte` | 0.9717 | 0.9683 | 0.9700 | 284 |
| `neutrophil` | 0.9727 | 0.9640 | 0.9683 | 666 |
| `platelet` | 1.0000 | 0.9957 | 0.9979 | 470 |

![Training Curves, Confusion Matrix, and ROC Curves](screenshots/training_result.png)

### Grad-CAM Visual Interpretation (Correct & Failure Cases)

![Grad-CAM Grid Across 8 Classes and Misclassifications](screenshots/gradcam_grid.png)

- **Correct Predictions:** Grad-CAM consistently localizes on clinically meaningful morphology—nuclear segmentation in `neutrophil`, dense purple granules in `basophil`, bilobed nucleus and eosinophilic granules in `eosinophil`, circular dense nucleus in `erythroblast`, kidney-shaped nucleus in `monocyte`, and the central thrombocyte fragment in `platelet` (ignoring surrounding erythrocytes).
- **Misclassification Insights:** As visible in the confusion matrix and the bottom two rows of `gradcam_grid.png`, the largest residual confusion occurs between biologically adjacent myeloid maturation stages (`immature granulocytes` vs. `neutrophil`: 18 + 20 errors), where transitional band-like nuclei blur the class boundary.

### Local CLI Prediction Demo & Automated Tests

```bash
# Single-image CLI inference + Grad-CAM output
python src/predict.py --input data/samples/eosinophil_01.png --output artifacts/demo_predict_eosinophil.png

# Run unit, integration, and isolated CLI end-to-end tests (23 tests)
python -m pytest -v tests/test_project.py
```

---

## 10. Dockerized Prediction App

The Streamlit prediction app is packaged into a lightweight CPU Docker image (`final-project-app:1.0`) containing `configs/`, `src/`, `app/`, and `models/best_model.pth`.

### Build & Run with Docker

```bash
# Build the Docker image
docker build -t final-project-app:1.0 .

# Run the container exposing port 8501
docker run -p 8501:8501 final-project-app:1.0
```

*(Alternatively, run locally without Docker via `streamlit run app/app.py`.)*

### How to Test the Upload UI

1. Make sure you have run `python src/data_download.py` so sample test PNGs exist locally in `data/samples/` (e.g., `eosinophil_01.png`, `neutrophil_01.png`, `platelet_01.png`).
2. Open **`http://localhost:8501`** in your browser.
3. Click **Browse files** (or drag and drop) and upload any `.png`/`.jpg` image from `data/samples/`.
4. Adjust the sidebar **Grad-CAM Overlay Opacity** or **Low-Confidence Warning Threshold** as needed and inspect the predicted class, confidence, Grad-CAM activation panels, and 8-class probability distribution.

---

## 11. Demo Screenshots (Dockerized App End-to-End)

### Running Dockerized Streamlit UI

![Dockerized Streamlit App Landing View](screenshots/docker_app_running.png)

### Live Prediction & Grad-CAM Output (`eosinophil_01.png` → `Eosinophil`, `97.07%`)

![Docker App Grad-CAM Prediction Output](screenshots/demo_output.png)

![Docker App Class Probability Distribution](screenshots/demo_probabilities.png)

---

## 12. Limitations & Future Improvements

### Known Limitations & Assumptions
1. **Single-Cell Cropped Input Assumption:** The model expects centered, single-cell blood smear crops (`224×224`), matching `BloodMNIST`. Uploading an uncropped whole-slide field containing dozens of overlapping cells will degrade reliability.
2. **Closed-Set Softmax Behavior:** Standard Softmax always distributes 100% probability across the 8 trained categories, even on out-of-distribution inputs (mitigated partially in the UI via the `< 60%` low-confidence warning banner).
3. **Single-Scanner Domain Specificity:** Training data originates from one clinical acquisition system (CellaVision DM96, Hospital Clinic of Barcelona); variations in Giemsa/Wright staining or microscope illumination across labs may cause domain shift.
4. **Coarse Grad-CAM Spatial Resolution:** Computing Grad-CAM on the final `7×7` convolutional feature map produces smooth, region-level heatmaps rather than pixel-exact organelle segmentation.
5. **Adjacency of Myeloid Maturation Stages:** `immature granulocytes` vs. `neutrophil` exhibit continuous morphological overlap, accounting for the largest share of test errors.

### Future Improvements
- **Two-Stage Detection + Classification:** Pair a cell detector (e.g., YOLOv8 / Faster R-CNN on BCCD or whole-smear slides) upstream of `EfficientNet-B0` to support full blood smear images.
- **Multi-Center Stain Normalization & Adaptation:** Incorporate Macenko/Reinhard stain normalization and external validation on datasets such as Raabin-WBC.
- **Higher-Resolution Explainability & Uncertainty:** Add Grad-CAM++ or Score-CAM alongside Monte Carlo Dropout / temperature scaling for stronger out-of-distribution rejection.
- **Pathological Class Expansion:** Extend beyond normal/immature peripheral cells to include malignant blasts (e.g., acute myeloid/lymphoblastic leukemia subtypes).

---

## 13. Final Project Report

- **Official Final Report PDF:** [`SICIP_Mrittika_Devi_Mati_100012928.pdf`](SICIP_Mrittika_Devi_Mati_100012928.pdf) (prepared following `SICIP_TEMPLATE_final_report.docx` from the shared Google Drive folder — Trainee: **Mrittika Devi Mati**, ID: **`100012928`**).
- **Markdown Version:** [`final_report.md`](final_report.md).
