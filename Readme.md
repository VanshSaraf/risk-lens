# 🔍 RiskLens

> **Tree Model + SHAP + LLM = Transparent, Auditable Risk Intelligence**

A production-grade, end-to-end ML + Explainable AI pipeline for probabilistic risk prediction — designed to be fast, interpretable, and clinically transparent. No black boxes.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Pipeline Architecture](#pipeline-architecture)
- [Dataset](#dataset)
- [Model](#model)
- [Explainability](#explainability)
- [Example Output](#example-output)
- [Tech Stack](#tech-stack)
- [Project Outputs](#project-outputs)
- [Future Work](#future-work)
- [Disclaimer](#disclaimer)

---

## Overview

**RiskLens** is an interpretable risk prediction system that:

- Aggregates multiple clinical and coagulation input signals
- Outputs a **calibrated probability** of patient risk
- Provides **SHAP-based feature attribution** for every prediction
- Generates **human-readable clinical reasoning** using a Large Language Model (LLM)

The pipeline is designed to replace opaque black-box predictions with transparent, auditable reasoning that clinical teams can understand and trust.

---

## Problem Statement

Modern ML models achieve high accuracy but fail clinicians in a critical way: **they don't explain why**. RiskLens addresses that by combining:

- **Gradient Boosted Trees** (LightGBM) for high-accuracy prediction
- **SHAP** for per-feature contribution attribution
- **LLM (Qwen)** for converting model outputs into plain-language explanations

---

## Pipeline Architecture

```
Raw Data (5M records)
        │
        ▼
  Data Balancing (350K)
        │
        ▼
  LightGBM Training
        │
        ▼
  Risk Probability Score
        │
        ▼
  SHAP Feature Contributions
        │
        ▼
  Modality-Level Grouping
  (Coagulation / Clinical / Surgical)
        │
        ▼
  LLM Natural Language Explanation
        │
        ▼
  ✅ Interpretable Risk Report
```

---

## Dataset

### Synthetic Data Generation

| Property              | Value                          |
|-----------------------|-------------------------------|
| Total records         | 5,000,000                     |
| Positive rate (raw)   | ~10%                          |
| Distribution          | Realistic logistic simulation |

### Features

| Feature             | Type        | Description                          |
|---------------------|-------------|--------------------------------------|
| `age`               | Continuous  | Patient age in years                 |
| `inr`               | Continuous  | International Normalized Ratio       |
| `aptt`              | Continuous  | Activated Partial Thromboplastin Time|
| `platelet`          | Continuous  | Platelet count (×10³/µL)             |
| `hemoglobin`        | Continuous  | Hemoglobin level (g/dL)              |
| `liver_disease`     | Binary      | Presence of liver disease            |
| `anticoagulant`     | Binary      | Anticoagulant use                    |
| `surgery_type`      | Categorical | Type of surgical procedure           |

### Dataset Balancing

| Split     | Samples |
|-----------|---------|
| Positive  | 175,000 |
| Negative  | 175,000 |
| **Total** | **350,000** |

---

## Model

**Algorithm:** LightGBM (Gradient Boosted Trees)

### Hyperparameters

```python
n_estimators   = 300
max_depth      = 6
learning_rate  = 0.05
```

### Performance

| Metric    | Value  |
|-----------|--------|
| AUC-ROC   | 0.8168 |
| Accuracy  | 75%    |
| Precision | Balanced |
| Recall    | Balanced |

---

## Explainability

### Feature Importance

Top contributing features (by SHAP magnitude):

```
1. INR            ████████████████  (highest)
2. Age            ████████████
3. Platelet       █████████
4. aPTT           ████████
5. Hemoglobin     ██████
```

### SHAP Interpretation (Example)

| Feature    | Direction | Impact         |
|------------|-----------|----------------|
| INR        | ↑         | Strong positive risk contribution |
| aPTT       | ↑         | Moderate positive risk contribution |
| Platelet   | ↓         | Negative contribution (protective) |

SHAP values enable **transparent, auditable predictions** — every score is traceable to a specific feature contribution.

### Modality-Level Attribution

Features are grouped into clinical modalities for high-level reasoning:

| Modality       | Features                              | Example Score |
|----------------|---------------------------------------|---------------|
| Coagulation    | INR, aPTT, Platelet, Hemoglobin       | 0.56          |
| Clinical       | Age, Liver Disease, Anticoagulant     | 0.22          |
| Surgical       | Surgery Type                          | 0.21          |

---

## Example Output

```
──────────────────────────────────────────────
  RISKLENS — PREDICTION REPORT
──────────────────────────────────────────────
  Risk Probability  :  82.3%
  Risk Level        :  HIGH

  Feature Contributions (SHAP):
    INR        →  +0.41  (elevated)
    aPTT       →  +0.18  (prolonged)
    Platelet   →  -0.09  (within range)
    Age        →  +0.12

  Modality Breakdown:
    Coagulation  →  56%
    Clinical     →  22%
    Surgical     →  21%

  LLM Reasoning:
  "This patient presents with an elevated INR and
   prolonged aPTT, indicating impaired coagulation
   function. Combined with the patient's age and
   surgical risk profile, RiskLens assigns a HIGH
   risk probability of 82.3%. Primary drivers are
   coagulation abnormalities."
──────────────────────────────────────────────
```

---

## Tech Stack

| Layer              | Library / Tool                |
|--------------------|-------------------------------|
| Data Generation    | NumPy, Pandas                 |
| Model Training     | LightGBM                      |
| Explainability     | SHAP                          |
| NL Reasoning       | Transformers (Qwen)           |
| Visualization      | Matplotlib                    |
| Language           | Python 3.10+                  |

---

## Project Outputs

| File                  | Description                              |
|-----------------------|------------------------------------------|
| `synthetic_5M.csv`    | Full synthetic dataset (5M records)      |
| `balanced_350K.csv`   | Balanced training dataset (350K records) |
| `lightgbm_model.pkl`  | Serialized LightGBM model (binary)       |
| `lightgbm_model.txt`  | LightGBM model (text format)             |

---

## Future Work

- [ ] Integration with real clinical datasets (with appropriate IRB approval)
- [ ] Time-series modeling for longitudinal patient risk tracking
- [ ] Probability calibration using Platt scaling or isotonic regression
- [ ] Web-based interactive dashboard for clinician-facing deployment
- [ ] Uncertainty quantification with confidence intervals
- [ ] Model drift monitoring for production environments

---



**Tree Model + SHAP + LLM = RiskLens** · *Making AI predictions transparent, one explanation at a time.*