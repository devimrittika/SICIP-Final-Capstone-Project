# Final Project Report

**Program:** Skills for Industry Competitiveness and Innovation Program (SICIP) — BRAC University  
**Certification Track:** Machine Learning and Deep Learning  
**Project Title:** Multi-Class Peripheral Blood Cell Classification Using Transfer Learning and Explainable AI (Grad-CAM)  
**Selected Domain:** Medical Image Analysis with Deep Learning  

> *Note: Copy the sections below into the official `SICIP_TEMPLATE_final_report.docx` template and export as `SICIP_NAME_ID.pdf` for final submission.*

---

## 1. Introduction

Automated hematology analysis plays a foundational role in clinical diagnostics, enabling rapid screening of infections, anemia, allergic reactions, and hematological malignancies through differential blood cell counting. Traditionally, laboratory technicians manually inspect stained peripheral blood smears under a microscope—a process that is labor-intensive, subjective, and susceptible to fatigue-induced error.

Deep Convolutional Neural Networks (CNNs) initialized via Transfer Learning have transformed medical image classification by transferring rich visual representations learned on large-scale datasets to specialized clinical domains. However, clinical adoption of deep learning requires more than high accuracy: practitioners need **transparency and visual interpretability** to verify that predictions rely on genuine cellular morphology rather than background artifacts.

This project presents a complete, reproducible deep learning system that classifies microscopic peripheral blood cells into **8 clinical categories**, tracks comparative experiments with **MLflow**, explains every prediction visually using **Gradient-weighted Class Activation Mapping (Grad-CAM)**, and serves real-time predictions through a **Dockerized Streamlit web application**.

---

## 2. Problem Statement

Given a microscopic RGB image of an isolated peripheral blood cell ($224 \times 224$ pixels), the objective is to:

1. Accurately classify the cell into one of **8 clinically distinct classes**: `basophil`, `eosinophil`, `erythroblast`, `immature granulocytes`, `lymphocyte`, `monocyte`, `neutrophil`, and `platelet`.
2. Mitigate **class imbalance** (`2.74×` ratio between the majority `neutrophil` class and minority `lymphocyte`/`basophil` classes) so minority cell types maintain high recall and F1-score.
3. Provide **interpretable visual explanations (Grad-CAM)** highlighting the cellular structures (nuclear lobes, cytoplasmic granules, cell boundaries) responsible for each prediction, along with a low-confidence warning for ambiguous or out-of-domain inputs.
4. Package the inference pipeline into a reproducible, **Docker-served web UI** runnable from a fresh GitHub clone without committing raw datasets.

---

## 3. Dataset

The project uses **BloodMNIST** from **MedMNIST v2** (hosted on Zenodo), derived from the Barcelona Peripheral Blood Cell (PBC) dataset published by Acevedo et al. (Hospital Clinic of Barcelona, captured via a CellaVision DM96 analyzer).

- **Total Samples:** `17,092` RGB images at `224 × 224` resolution.
- **Official Pre-Defined Splits (Zero Data Leakage):**
  - Training set: `11,959` images (70%)
  - Validation set: `1,712` images (10%)
  - Held-out Test set: `3,421` images (20%)
- **Automated Acquisition:** In compliance with repository hygiene rules, no dataset files are stored on GitHub (`data/` is listed in `.gitignore`). Running `python src/data_download.py` automatically downloads `bloodmnist_224.npz` into `data/raw/` with MD5 checksum verification and exports 24 sample test PNGs into `data/samples/`.

### Dataset Class Distribution

| Class Index | Class Name | Train | Validation | Test | Total | Train Share (%) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | `basophil` | 852 | 122 | 244 | 1,218 | 7.12% |
| 1 | `eosinophil` | 2,181 | 312 | 624 | 3,117 | 18.24% |
| 2 | `erythroblast` | 1,085 | 155 | 311 | 1,551 | 9.07% |
| 3 | `immature granulocytes` | 2,026 | 290 | 579 | 2,895 | 16.94% |
| 4 | `lymphocyte` | 849 | 122 | 243 | 1,214 | 7.10% |
| 5 | `monocyte` | 993 | 143 | 284 | 1,420 | 8.30% |
| 6 | `neutrophil` | 2,330 | 333 | 666 | 3,329 | 19.48% |
| 7 | `platelet` | 1,643 | 235 | 470 | 2,348 | 13.74% |
| **Total** | **8 Classes** | **11,959** | **1,712** | **3,421** | **17,092** | **100.00%** |

Exploratory Data Analysis (`notebooks/exploration.ipynb`) confirmed clean `224 × 224 × 3` uint8 images and highlighted the class imbalance, motivating inverse-frequency class weighting and Macro-F1 as the primary model-selection metric.

---

## 4. Methodology

### 4.1 Preprocessing and Domain-Specific Augmentation
- **Normalization:** Images are scaled to `[0, 1]` and normalized with ImageNet channel statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
- **Training Augmentations:** Random horizontal flips ($p=0.5$), random vertical flips ($p=0.5$), random rotations ($\pm 15^\circ$), and subtle brightness/contrast/saturation jitter. Because microscopic blood cells have no canonical orientation on a slide, flips and rotations are clinically valid label-preserving transformations.

### 4.2 Transfer Learning and Two-Stage Fine-Tuning
Three ImageNet-pretrained architectures were evaluated in `src/model.py`:
1. **`ResNet18`** (Frozen Backbone Baseline): Pretrained convolutional features frozen; only the dropout + linear classification head trained.
2. **`MobileNetV3-Large`** (Two-Stage Top-Block Fine-Tuning): Stage 1 warms up the classification head for 1 epoch (`lr = 1e-3`); Stage 2 unfreezes the top semantic blocks (`features[-2:]`) and classifier for Epochs 2–3 (`lr = 5e-4`, `CosineAnnealingLR`).
3. **`EfficientNet-B0`** (Tuned & Class-Weighted Candidate): Stage 1 head warmup (Epoch 1) followed by Stage 2 `top_blocks` fine-tuning (Epochs 2–4), combined with **inverse-frequency normalized class weights** and **label smoothing (`0.05`)** in `CrossEntropyLoss`, `AdamW` (`weight_decay = 1e-4`), and `dropout = 0.2`.

Partial top-block unfreezing preserves general edge/texture filters in early layers while adapting high-level morphological detectors to blood cell nuclei and granules—also reducing CPU training time by ~2–3× and keeping final model weights compact (`15.61 MB`).

### 4.3 Explainable AI via Grad-CAM
In `src/gradcam.py`, Grad-CAM hooks capture the forward feature maps $A^k \in \mathbb{R}^{u \times v}$ and backward gradients $\frac{\partial y^c}{\partial A^k}$ from the final spatial convolutional block (`features[-1]` in `EfficientNet-B0`). Channel importance weights are computed via global average pooling:

$$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$

The resulting activation map is bilinearly upsampled to `224 × 224`, normalized to `[0, 1]`, mapped to a Jet colormap, and alpha-blended onto the input blood cell image. All in-place activations are disabled at model construction so gradient hooks operate reliably on any architecture.

---

## 5. MLflow Experiments

All training runs were tracked under the MLflow experiment **`Blood_Cell_Transfer_Learning`** (`tracking_uri: file:./mlruns`). Each run logged hyperparameters, epoch-level training/validation curves, test-set evaluation metrics, `config.yaml`, `confusion_matrix.png`, `roc_curves.png`, `gradcam_grid.png`, and `classification_report.json`.

### Experimental Comparison

| Run Name | Backbone | Strategy | Class Weights / Smoothing | Best Val Macro-F1 | Test Accuracy | Test Macro-F1 | Test Macro Precision | Test Macro Recall | Test ROC-AUC (OvR) | Duration (CPU) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `run1_resnet18_frozen_baseline` | `resnet18` | 2 epochs frozen | No / `0.00` | 0.8532 | 86.88% | 0.8455 | 0.8937 | 0.8281 | 0.9897 | 52.49 min |
| `run2_mobilenetv3_large_finetune` | `mobilenet_v3_large` | 1 frozen + 2 `top_blocks` | No / `0.00` | **0.9779** | 96.93% | 0.9671 | 0.9692 | 0.9658 | **0.9988** | 47.04 min |
| `run3_efficientnet_b0_weighted_finetune` | `efficientnet_b0` | 1 frozen + 3 `top_blocks` | **Yes / `0.05`** | 0.9727 | **97.43%** | **0.9745** | **0.9725** | **0.9768** | 0.9987 | 75.17 min |

**Key Findings:**
- Unfreezing only the top semantic blocks jumped test accuracy by **+10.05% to +10.55%** over the frozen `ResNet18` baseline (`86.88%` → `96.93%` / `97.43%`).
- Adding inverse-frequency class weights and label smoothing in `EfficientNet-B0` improved **Test Macro-F1** from `0.9671` (`MobileNetV3-Large`) to **`0.9745`** and boosted **Test Macro Recall** to **`0.9768`**, confirming stronger generalization on minority classes such as `basophil` (`99.18%` recall) and `lymphocyte` (`99.59%` recall).

*(Insert `screenshots/mlflow_runs.png` and `screenshots/mlflow_charts.png` in the `.docx` report here.)*

---

## 6. Results & Error Analysis

The promoted **`EfficientNet-B0`** checkpoint (`models/best_model.pth`, `15.61 MB`) was evaluated across all **3,421 held-out test images** via `src/evaluate.py`:

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | ---: |
| `basophil` | 0.9237 | 0.9918 | 0.9565 | 244 |
| `eosinophil` | 0.9984 | 0.9984 | 0.9984 | 624 |
| `erythroblast` | 0.9967 | 0.9678 | 0.9821 | 311 |
| `immature granulocytes` | 0.9408 | 0.9326 | 0.9367 | 579 |
| `lymphocyte` | 0.9758 | 0.9959 | 0.9857 | 243 |
| `monocyte` | 0.9717 | 0.9683 | 0.9700 | 284 |
| `neutrophil` | 0.9727 | 0.9640 | 0.9683 | 666 |
| `platelet` | 1.0000 | 0.9957 | 0.9979 | 470 |
| **Macro Avg / Total** | **0.9725** | **0.9768** | **0.9745** | **3,421** |

- **Grad-CAM Verification:** On correct predictions, Grad-CAM focuses tightly on diagnostic features—such as the bilobed nucleus and eosinophilic granules in `eosinophil`, segmented lobes in `neutrophil`, dense round nuclei in `erythroblast`/`lymphocyte`, and the central thrombocyte fragment in `platelet`.
- **Error Analysis:** The confusion matrix shows that nearly all misclassifications occur between biologically adjacent granulocytic stages—specifically `immature granulocytes` vs. `neutrophil` (18 and 20 errors) and `immature granulocytes` vs. `basophil` (16 errors). Grad-CAM on misclassified neutrophils reveals attention on transitional band-shaped nuclei or pinkish cytoplasmic staining.

*(Insert `screenshots/training_result.png` and `screenshots/gradcam_grid.png` in the `.docx` report here.)*

---

## 7. Prediction Pipeline

The inference pipeline supports both CLI execution (`src/predict.py`) and interactive web serving (`app/app.py`):

1. Loads `models/best_model.pth` and `models/model_metadata.json` (`backbone`, `image_size`, `class_names`, normalization statistics, and verified test metrics).
2. Preprocesses any uploaded `.png`/`.jpg`/`.jpeg` cell image to `224 × 224` RGB and normalizes it.
3. Executes forward pass + Grad-CAM backward pass in a single step, returning:
   - Top predicted class & calibrated confidence percentage.
   - Low-confidence safety warning whenever confidence `< 60%` (configurable in the UI).
   - 3-panel visual explanation (Original Image, Grad-CAM Heatmap, Blended Overlay).
   - Morphological context note and sorted 8-class probability bar chart + table.

End-to-end verification on `data/samples/eosinophil_01.png` correctly predicted **`Eosinophil` with `97.07%` confidence** in both the CLI and the live Dockerized UI.

---

## 8. Docker Setup

To ensure zero-friction deployment across environments, the Streamlit prediction application is containerized using `Dockerfile`:

- **Base Image:** `python:3.9-slim`
- **Dependencies:** Installs CPU-only `torch` and `torchvision` wheels alongside `streamlit`, `pillow`, `opencv-python-headless`, `numpy`, `pandas`, `matplotlib`, and `PyYAML`.
- **Context Isolation:** `.dockerignore` excludes `data/`, `mlruns/`, `notebooks/`, `screenshots/`, and `.git/`, keeping the image lean.
- **Healthcheck & Serving:** Exposes port `8501` with a built-in `/_stcore/health` check and launches `streamlit run app/app.py --server.port=8501 --server.address=0.0.0.0`.

```bash
docker build -t final-project-app:1.0 .
docker run -p 8501:8501 final-project-app:1.0
```

*(Insert `screenshots/docker_app_running.png`, `screenshots/demo_output.png`, and `screenshots/demo_probabilities.png` in the `.docx` report here.)*

---

## 9. Limitations

1. **Single-Cell Crop Assumption:** The pipeline classifies centered single-cell crops (`224×224`) rather than full multi-cell blood smear slides.
2. **Closed-Set Softmax Output:** Predictions are constrained to the 8 trained categories; out-of-distribution images still sum to 100%, though flagged when top confidence falls below 60%.
3. **Single-Center Domain Bias:** BloodMNIST originates from one scanner (`CellaVision DM96`) and laboratory staining protocol, so external labs may introduce color/illumination shift.
4. **Coarse Grad-CAM Spatial Resolution:** `7 × 7` final conv activations localize broad cellular regions rather than fine sub-cellular contours.
5. **Maturation Boundary Overlap:** Morphological continuity between `immature granulocytes` and mature `neutrophil` accounts for the primary confusion pair.

---

## 10. Future Work

1. Integrate a **two-stage object detection + classification** pipeline (e.g., YOLOv8 + EfficientNet-B0) to localize and classify multiple cells directly from whole blood smear images.
2. Apply **stain normalization** (Macenko/Reinhard) and external cross-dataset validation (e.g., Raabin-WBC) to improve cross-scanner robustness.
3. Add **uncertainty quantification** (temperature scaling / MC Dropout) and higher-resolution XAI methods (Grad-CAM++ / LayerCAM).
4. Expand class coverage to include **pathological blasts and abnormal RBC morphologies** (e.g., leukemia blasts, sickle cells) for broader clinical screening utility.
