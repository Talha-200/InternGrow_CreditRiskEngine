# Predictive Credit Risk Engine

A production-style ML pipeline that classifies loan applicants as **good** or **bad** credit risk, built for the InternGrow Machine Learning Track (Task 1, with the SMOTE + feature-importance upgrade feature included).

## Problem Statement
Lenders need to estimate the probability that an applicant will default before approving a loan. This project trains and compares classification models on the **UCI German Credit dataset** (1,000 applicants, 20 features) and handles the dataset's natural class imbalance (~70% good / 30% bad) using **SMOTE**.

## Architecture

```
credit-risk-engine/
├── src/
│   ├── config.py          # paths & hyperparameters, single source of truth
│   ├── logger.py          # shared structured logging
│   ├── data_loader.py     # data ingestion (OpenML fetch + local caching)
│   ├── preprocessing.py   # ColumnTransformer: scaling + one-hot encoding
│   ├── model.py           # model registry + SMOTE pipeline assembly
│   ├── evaluate.py        # metrics, confusion matrix, ROC curve, feature importance
│   └── train.py           # orchestrates the full train/eval/save flow
├── notebooks/
│   └── credit_risk_colab.ipynb   # run end-to-end in Google Colab
├── models/                 # saved .joblib pipelines (gitignored)
├── reports/                # generated plots & metrics (gitignored)
├── main.py                 # CLI entry point
└── requirements.txt
```

The pipeline is intentionally split into single-responsibility modules (data → preprocessing → model → evaluation) rather than one notebook cell doing everything. This means:
- Preprocessing logic is identical at train and inference time (no train/serve skew).
- SMOTE is applied **inside** the cross-validation pipeline, only to training folds — avoiding leakage into the test set.
- Any module can be unit-tested or swapped independently (e.g., add XGBoost to `model.py` without touching anything else).

## Dataset
[UCI German Credit Data](https://www.openml.org/d/31) (OpenML id `credit-g`), fetched automatically via `sklearn.datasets.fetch_openml` and cached locally.

## How to Run

### Option A — Google Colab (recommended for this internship)
Open `notebooks/credit_risk_colab.ipynb` in Colab and run all cells. It installs dependencies, clones this repo's logic, trains both models, and displays all plots inline.

### Option B — Local / CLI
```bash
pip install -r requirements.txt
python main.py --model all          # trains & compares Logistic Regression and Decision Tree
python main.py --model logistic_regression
```

## Models & Results
Two classifiers are trained and compared:
- **Logistic Regression** — interpretable baseline
- **Decision Tree** — captures non-linear interactions

Metrics reported: **F1-score** and **ROC-AUC** (chosen over plain accuracy because the dataset is imbalanced — accuracy alone would be misleading).

Run `python main.py` and check `reports/model_comparison.csv` for the latest numbers, plus `reports/*.png` for confusion matrices, ROC curves, and feature-importance plots.

## Upgrade Feature (implemented)
- ✅ SMOTE oversampling for the minority ("bad" risk) class, applied correctly within the pipeline.
- ✅ Feature importance plots for both models (coefficients for Logistic Regression, Gini importance for the Decision Tree).

## Author
Built as part of the InternGrow Machine Learning Track internship.
