# 🚦 Traffic Demand Forecasting Pipeline

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Latest-ff007f.svg)](https://catboost.ai/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Latest-00a2ed.svg)](https://github.com/microsoft/LightGBM)
[![Optuna](https://img.shields.io/badge/Optuna-Tuned-blueviolet.svg)](https://optuna.org/)

An end-to-end, high-performance machine learning pipeline designed to predict normalized traffic demand `(0.0 - 1.0)` for road segments identified by geohashes. The model utilizes a **Stacked Ensemble** of PyTorch, CatBoost, and LightGBM models, combined with a **Ridge Meta-Learner** and a final **Confident Pseudo-Labeling** pass.

> [!NOTE]
> This pipeline reaches an Out-Of-Fold (OOF) **R² score of 0.9614** (96.14/100) on the evaluation set.

---

## 🏗️ Architecture System Overview

The pipeline leverages a robust two-level stacking framework with cross-validation to prevent leakage, followed by pseudo-label expansion on the test set.

```mermaid
graph TD
    A[Raw Data: Train & Test] --> B[Feature Engineering & Geohash Decoding]
    B --> C[OOF Target Encodings & Scaling]
    C --> D[5-Fold CV Splits]
    D --> E1[Level-1: PyTorch TabularNet]
    D --> E2[Level-1: CatBoost Regressor]
    D --> E3[Level-1: LightGBM Regressor]
    E1 -->|OOF Val Preds| F[Meta-Feature Train Matrix]
    E2 -->|OOF Val Preds| F
    E3 -->|OOF Val Preds| F
    E1 -->|Avg Test Preds| G[Meta-Feature Test Matrix]
    E2 -->|Avg Test Preds| G
    E3 -->|Avg Test Preds| G
    F --> H[Level-2: Ridge Meta-Learner]
    G --> H
    H -->|Stacked Train Predictions| I[Stacked Test Predictions]
    I --> J[Confident Pseudo-Labeling Filter]
    J -->|Filter Low Model Disagreement Test Rows| K[Expanded Training Dataset]
    K --> L[Final Level-1 CatBoost Model]
    L --> M[Final Blend: 60% Stacked + 40% Final CB]
    M --> N[Submission Output: upgraded_final_submission.csv]
```

---

## ⚡ Key Highlights & Feature Engineering

1. **Geohash coordinate extraction**: Decodes raw geohash index strings to physical lat/lon coordinates. Uses center centroid coordinates to compute Euclidean distance to center and city quadrants (NE/NW/SE/SW).
2. **Cyclic time encoding**: Transforms timestamps from `HH:MM` into continuous sine and cosine representations on a 24-hour cycle to maintain continuity across midnight.
3. **Out-of-fold target encoding**: Minimizes target leakage by computing fold-aware target statistics for crucial interaction groups (e.g. `geohash x hour_of_day`, `geohash x day`, `geohash x is_rush_hour`).
4. **Imputation & interactions**: Robust median imputation for temperature and categorical grouping for road types, coupled with interaction terms (`lane x temp`, `distance x rush_hour`, etc.).

---

## 📂 Structured Project Layout

```text
├── data/                             # Raw dataset directory
│   ├── train.csv                     # Training data (~77k rows)
│   ├── test.csv                      # Test data (~41k rows)
│   └── sample_submission.csv         # Submission template
├── notebooks/
│   └── submission.ipynb              # Original Kaggle notebook
├── src/                              # Source code directory
│   ├── __init__.py
│   ├── config.py                     # Project configuration, hyperparams, and paths
│   ├── features.py                   # Decoding, target encoding, & preprocessing steps
│   ├── models.py                     # Neural Net definitions & model training helpers
│   └── pipeline.py                   # Master orchestrator script (cross-validation, stacking, etc.)
├── requirements.txt                  # Python library requirements
├── approach.txt                      # Summary approach writeup
└── README.md                         # Project portal & documentation
```

---

## 📊 Model Evaluation Results (5-Fold CV)

| Model Name | Type | OOF R² Score | Key Details |
| :--- | :--- | :--- | :--- |
| **EmbeddingTabularNet** | PyTorch MLP | `0.9532` | 2-layer MLP with entity embeddings and skip projections |
| **CatBoostRegressor** | Tree Gradient Boosting | `0.9606` | Tuned using Optuna TPE sampler |
| **LightGBM** | Histogram Tree Boosting | `0.9595` | Fast learning with histogram splits |
| **Stacked Ridge Blend** | Meta-Learner | **`0.9614`** | Stacked Ridge model blending level-1 predictions |

---

## 🚀 Execution & Setup Guide

### 1. Environment Setup

Clone the repository and install dependencies in a virtual environment:

```bash
# Create a virtual environment
python -m venv venv
source venv/Scripts/activate  # On Windows: .\venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 2. Run a Fast Verification (Dry Run)

To verify the installation and code logic in **under 10 seconds**, run the pipeline with the `--dry-run` flag. This truncates the dataset and trains models with minimal iterations to prove the code works end-to-end:

```bash
python src/pipeline.py --dry-run
```

### 3. Run the Full Stacked Pipeline

To execute the entire 5-fold cross-validation, Ridge stacking, pseudo-labeling, and blend predictions, run:

```bash
python src/pipeline.py
```

This will output `upgraded_final_submission.csv` to the project root directory.
