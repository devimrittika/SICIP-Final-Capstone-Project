# Final Capstone Project Report

**Program:** Skills for Industry Competitiveness and Innovation Program (SICIP) — Advanced Training on Semiconductor and ICT Technology, BRAC University (Batch 2)  
**Project Title:** Multi-Class Peripheral Blood Cell Classification Using Transfer Learning and Explainable AI (Grad-CAM)  
**Selected Domain:** Medical Image Analysis with Deep Learning  
**Submitted by:** Mrittika Devi Mati (Trainee ID: `100012928`)  
**Submission Date:** 28 November 2026  
**Official Report PDF:** [`SICIP_Mrittika_Devi_Mati_100012928.pdf`](SICIP_Mrittika_Devi_Mati_100012928.pdf)

---

## 1. Introduction

### 1.1 Brief Introduction
This capstone project is developed under the approved domain of **Medical Image Analysis with Deep Learning**. It implements an end-to-end, reproducible multi-class deep learning classification and Explainable AI (XAI) system for microscopic peripheral blood cell images using ImageNet-pretrained Convolutional Neural Network (CNN) backbones and Gradient-weighted Class Activation Mapping (Grad-CAM). The main purpose is to accurately automate the differentiation of eight peripheral blood cell types while providing visual anatomical explanations. In the final system, a user uploads a microscopic blood cell image through a Dockerized Streamlit web application, and the promoted `EfficientNet-B0` model displays the predicted class, calibrated confidence score, a low-confidence safety check, class probability distribution, and side-by-side Grad-CAM heatmaps.

### 1.2 Problem Statement
Manual microscopic inspection of stained peripheral blood smears is slow, labor-intensive, and subject to inter-observer variability—especially across visually similar granulocytic maturation stages or rare leukocyte subtypes. Black-box classifiers also lack interpretability.
- **System Input:** A single-cell microscopic peripheral blood smear image (`.png`, `.jpg`, or `.jpeg`), standardized to `224×224` RGB.
- **System Output:** Predicted cell class among 8 clinical classes, confidence percentage, sorted class probability distribution, morphological context summary, and Grad-CAM activation & overlay maps.
- **Target Users:** Hematology laboratory technicians, clinical researchers, medical AI students, and diagnostic screening workflows.
- **Why This Matters:** Accurate differential blood cell classification assists screening for infections, inflammation, anemia, and hematologic disorders, while Grad-CAM ensures predictions rely on true cell anatomy rather than background artifacts.

### 1.3 Objectives
1. Build a leakage-free, automated data acquisition and preprocessing pipeline for `BloodMNIST (224×224)` with domain-valid microscopy augmentations and inverse-frequency class weights.
2. Train and compare multiple transfer learning backbones (`ResNet18`, `MobileNetV3-Large`, `EfficientNet-B0`) using two-stage partial fine-tuning tracked reproducibly with MLflow.
3. Integrate hook-based Grad-CAM explainability into both CLI evaluation (correct and failure-case grids) and real-time interactive inference.
4. Serve the prediction pipeline through an interactive Streamlit UI packaged in a lightweight CPU Docker container (`final-project-app:1.0`) exposing port `8501`.
5. Maintain clean modular code, 23 automated unit/integration/E2E tests (`tests/test_project.py`), committed MLflow evidence (`mlruns/`), and zero committed datasets for fresh-clone reproducibility.

---

## 2. Dataset and Preparation

### 2.1 Dataset Description
- **Dataset Name & Source:** `BloodMNIST` from MedMNIST v2 (Zenodo Record `10519652`), standardized from the Barcelona Peripheral Blood Cell (PBC) dataset by Acevedo et al. (Hospital Clinic of Barcelona, CellaVision DM96; Mendeley Data DOI: `10.17632/snkd93bnjr.1`).
- **Number of Samples:** `17,092` RGB images partitioned into official benchmark splits: `11,959` Train (70%), `1,712` Validation (10%), and `3,421` Held-out Test (20%).
- **Number of Classes:** `8` classes (`basophil`, `eosinophil`, `erythroblast`, `immature granulocytes`, `lymphocyte`, `monocyte`, `neutrophil`, `platelet`).
- **Input Type & Target Variable:** `224 × 224 × 3` uint8 RGB images; discrete multi-class integer label $y \in \{0, \dots, 7\}$.

| Index | Blood Cell Class | Train | Val | Test | Total | Train Share | Loss Weight |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| 0 | `basophil` | 852 | 122 | 244 | 1,218 | 7.12% | 1.4975 |
| 1 | `eosinophil` | 2,181 | 312 | 624 | 3,117 | 18.24% | 0.5850 |
| 2 | `erythroblast` | 1,085 | 155 | 311 | 1,551 | 9.07% | 1.1759 |
| 3 | `immature granulocytes` | 2,026 | 290 | 579 | 2,895 | 16.94% | 0.6298 |
| 4 | `lymphocyte` | 849 | 122 | 243 | 1,214 | 7.10% | 1.5028 |
| 5 | `monocyte` | 993 | 143 | 284 | 1,420 | 8.30% | 1.2849 |
| 6 | `neutrophil` | 2,330 | 333 | 666 | 3,329 | 19.48% | 0.5476 |
| 7 | `platelet` | 1,643 | 235 | 470 | 2,348 | 13.74% | 0.7766 |

### 2.2 Data Access
No dataset files are committed to GitHub (`data/*` is excluded in `.gitignore`, preserving `data/.gitkeep`). `src/data_download.py` automatically downloads `bloodmnist_224.npz` into `data/raw/` via `medmnist` with MD5 checksum verification and zero credentials, and exports 24 unseen test PNGs (3 per class) into `data/samples/`.

### 2.3 Preprocessing
- **Resizing & Normalization:** RGB conversion (with EXIF orientation correction in inference), resizing to `224×224`, tensor scaling to `[0, 1]`, and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Splits & Integrity:** Official MedMNIST splits preserved; byte-level verification confirmed `24/24` images in `data/samples/` belong exclusively to the `test` split.
- **Augmentation & Imbalance:** Training uses random horizontal/vertical flips ($p=0.5$), rotations ($\pm 15^\circ$), and subtle color jitter. Inverse-frequency normalized class weights are computed strictly from training labels (`2.74×` ratio between `neutrophil` and `lymphocyte`).

---

## 3. Methodology

### 3.1 Course Techniques Used

| Technique | Where used |
| :--- | :--- |
| Exploratory Data Analysis (EDA) | `notebooks/exploration.ipynb` |
| Data preprocessing & microscopy augmentation | `src/dataset.py` |
| Imbalanced learning (inverse-frequency class weights) | `src/dataset.py`, `src/train.py` |
| Transfer learning & multi-backbone factory | `src/model.py` (`ResNet18`, `MobileNetV3-Large`, `EfficientNet-B0`, `DenseNet121`) |
| Two-stage partial fine-tuning & cosine scheduling | `src/model.py`, `src/train.py` |
| Hyperparameter & loss ablation tuning | `configs/config.yaml`, `src/train.py` |
| MLflow experiment tracking | `src/train.py`, `mlruns/` (`Blood_Cell_Transfer_Learning`) |
| Multi-class evaluation & error analysis | `src/evaluate.py` |
| Explainable AI (Grad-CAM) | `src/gradcam.py`, `src/evaluate.py` |
| Interactive UI & CLI serving | `app/app.py` (Streamlit), `src/predict.py` |
| Dockerized prediction app | `Dockerfile`, `.dockerignore` |
| Automated testing & reproducibility | `tests/test_project.py`, `configs/config.yaml` |

### 3.2 Model Architecture
Three ImageNet-pretrained architectures (`ResNet18`, `MobileNetV3-Large`, `EfficientNet-B0`) were implemented in `src/model.py` with regularized 8-class heads (`Dropout(0.2) + Linear`). Lightweight models keep weights compact (`15.61 MB` for `EfficientNet-B0`) for fast CPU Docker serving and GitHub-safe `mlruns/` commits. In-place activations are disabled so `GradCAM` (`src/gradcam.py`) hooks cleanly onto `features[-1]` (`7×7` spatial grid) and upsamples heatmaps to `224×224`.

### 3.3 Training Strategy
Executed on 4-core CPU (`PyTorch 2.8.0+cpu`, `threads=4`, `batch_size=64`, `seed=42`) using two-stage fine-tuning: Stage 1 warms up the head (`freeze_epochs=1`, `AdamW` `lr=1e-3`); Stage 2 unfreezes only top semantic blocks (`mode='top_blocks'`, `lr=5e-4`, `CosineAnnealingLR`). Run 3 adds inverse-frequency class weights and label smoothing (`0.05`). Best checkpoints per run are chosen by validation Macro-F1, and the winning model (`EfficientNet-B0`) is promoted to `models/best_model.pth`.

---

## 4. Experiments and Results

### 4.1 MLflow Tracking
Logged under `file:./mlruns` (`Blood_Cell_Transfer_Learning`) across 3 comparative runs with `mlruns/` preserved in Git:

| Run Name | Backbone | Strategy | Weights / Smooth | Best Val F1 | Test Acc | Test Macro-F1 | Test ROC-AUC | CPU Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `run1_resnet18_frozen_baseline` | `resnet18` | 2 ep frozen | No / `0.00` | 0.8532 | 86.88% | 0.8455 | 0.9897 | 52.49 min |
| `run2_mobilenetv3_large_finetune` | `mobilenet_v3_large` | 1 frz + 2 top | No / `0.00` | **0.9779** | 96.93% | 0.9671 | **0.9988** | 47.04 min |
| `run3_efficientnet_b0_weighted_finetune` | `efficientnet_b0` | 1 frz + 3 top | **Yes / `0.05`** | 0.9727 | **97.43%** | **0.9745** | 0.9987 | 75.17 min |

![MLflow Runs](screenshots/mlflow_runs.png)

### 4.2 Evaluation Results (`3,421` Held-Out Test Images — `EfficientNet-B0`)

| Metric | Value |
| :--- | :--- |
| Test Accuracy | **97.43%** (`0.9743`) |
| Test Macro-F1 | **97.45%** (`0.9745`) |
| Test Macro Precision | **97.25%** (`0.9725`) |
| Test Macro Recall | **97.68%** (`0.9768`) |
| Test Macro ROC-AUC (OvR) | **0.9987** |

Top-block fine-tuning improved accuracy by +10.55% over the frozen baseline, and class weighting gave minority classes `lymphocyte` and `basophil` `99.59%` and `99.18%` recall respectively. Residual errors mainly occur between adjacent granulocyte stages (`immature granulocytes` vs. `neutrophil`).

![Evaluation Results](screenshots/training_result.png)
![Grad-CAM Grid](screenshots/gradcam_grid.png)

---

## 5. Prediction App and Docker

### 5.1 Prediction Pipeline
Users upload a `.png`/`.jpg`/`.jpeg` image → preprocessed (`224×224` RGB + normalization) → `EfficientNet-B0` computes Softmax probabilities + `GradCAM` generates normalized heatmap & overlay → displays class, confidence, `< 60%` low-confidence warning, 3 visual panels, morphological context, and sorted 8-class probability bar chart.

### 5.2 Prediction UI
Built in Streamlit (`app/app.py`) with interactive opacity and confidence-threshold sliders. Uploading `eosinophil_01.png` predicted `Eosinophil` at `97.07%` confidence with Grad-CAM focusing on the bilobed nucleus and eosinophilic granules.

![Docker App Running](screenshots/docker_app_running.png)
![Demo Output](screenshots/demo_output.png)

### 5.3 Docker Serving
Containerized via `Dockerfile` (`python:3.9-slim` + CPU PyTorch wheels + Streamlit on port `8501` with healthcheck), excluding `data/` and `mlruns/` via `.dockerignore`. See `README.md` for build and run commands.

---

## 6. Repository and Reproducibility

### 6.1 Repository Structure
Includes `README.md`, `final_report.md`, `SICIP_Mrittika_Devi_Mati_100012928.pdf`, `requirements.txt`, `.gitignore`, `.dockerignore`, `Dockerfile`, `configs/`, `src/` (`data_download.py`, `dataset.py`, `model.py`, `gradcam.py`, `train.py`, `evaluate.py`, `predict.py`, `utils.py`), `app/`, `notebooks/`, `tests/`, `mlruns/`, `screenshots/`, `models/`, `data/.gitkeep`, and `artifacts/.gitkeep`.

### 6.2 GitHub Rules
Raw data (`data/`), virtual environments, caches (`__pycache__/`, `.pytest_cache/`), and temp artifacts are excluded via `.gitignore`; `mlruns/` is committed; all tracked files are `< 17 MB`.

### 6.3 Reproducibility
From a fresh clone: (1) install `requirements.txt`, (2) fetch `BloodMNIST` into `data/` via `src/data_download.py`, (3) run training with MLflow tracking, (4) review runs in MLflow UI, (5) run test evaluation, and (6) build and run the Dockerized Streamlit app on port `8501`.

---

## 7. Limitations and Future Work

### 7.1 Limitations
Single-cell crop assumption (`224×224`), `2.74×` class imbalance and single-scanner domain (`CellaVision DM96`), closed-set Softmax behavior (mitigated by `<60%` warning), coarse `7×7` Grad-CAM resolution with overlap between `immature granulocytes` and `neutrophil`, and slow local CPU training throughput.

### 7.2 Future Improvements
Multi-center datasets & stain normalization (e.g., Raabin-WBC), two-stage detection + classification (YOLOv8 + EfficientNet-B0) for whole smears, GPU hyperparameter optimization (Optuna), higher-resolution XAI (Grad-CAM++ / LayerCAM) + uncertainty calibration, and FastAPI + PDF report export.

---

## 8. Conclusion
This project delivers a reproducible, interpretable 8-class blood cell classification pipeline achieving **97.43% accuracy**, **97.45% Macro-F1**, and **0.9987 ROC-AUC** with `EfficientNet-B0`, tracked across 3 MLflow runs, verified by 23 automated `pytest` tests and fresh-clone checks, and deployed via a Dockerized Streamlit Grad-CAM application.

---

## Appendix

### A. Final Submission Checklist
- [x] Selected approved domain (`Medical image analysis with deep learning`)
- [x] Public GitHub repository ready
- [x] Dataset not committed (`data/` gitignored); auto-downloads into `data/`
- [x] Training uses MLflow (`mlruns/` committed, 3 runs logged, screenshots included)
- [x] Prediction app supports upload and runs in Docker (screenshots included)
- [x] Course techniques explicitly documented
- [x] Deadline respected: **28 November 2026, 11:59 pm sharp**

### B. Final Notes
This project satisfies the mandatory certification requirement for the **SICIP Machine Learning and Deep Learning** program at BRAC University.
