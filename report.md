# Lab 4 Report — Support Vector Machines
## Benjamin Huh, ENGS 106 Winter 2026, Professor Chin
### February 23, 2026

## Overview
Goal: build an SVM classifier (no sklearn SVM) for Fashion-MNIST (subset), compare one-vs-rest vs one-vs-one, tune hyperparameters, and evaluate with accuracy and a confusion matrix.

## Data and Preprocessing
- Dataset: `fashion-mnist_train.csv` (first 2,000 examples).
- Split: 90% train / 10% test with `train_test_split(random_state=42)`.
- Labels per class in train set: 0–9 with counts shown in the notebook (e.g., class 0: 197, class 1: 182, …).
- Features normalized to `[0,1]`: `X = X.astype(float) / 255.0` to keep the RBF kernel stable.

## Implementation Summary (Task 1 & 2)
- Kernel function `nonlinear_kernel` supports `rbf` (default), `poly`, `sigmoid`, `linear`; default γ = 1/d.
- Custom SVM (primal not used) solved via cvxopt QP:
  - Gram matrix `K = kernel(X, X)`.
  - Solve for α with constraints `0 ≤ α_i ≤ C`, `yᵀα = 0`.
  - Support vectors: α > 1e-5; bias from margin SVs.
  - Decision function: `f(x) = Σ α_i y_i k(x_i, x) + b`; `predict = sign(f)`.

## Task 3 — Multiclass Voting
- One-vs-Rest (OvR): one binary SVM per class, pick class with max decision score.
- One-vs-One (OvO): one SVM per class pair, majority vote.
- Untuned test results (from notebook):
  - OvR accuracy (C=5.0, γ=1e-3): **0.825**
  - OvO accuracy (C=5.0, γ=1e-3): **0.810**

## Task 4 — Hyperparameter Tuning
- Grid on a held-out validation split (800 train / 200 val):
  - C ∈ {0.5, 1.0, 2.0, 5.0}
  - γ ∈ {1e-4, 5e-4, 1e-3, 2e-3, 5e-3}
- Best from grid: **C = 5.0**, **γ = 0.005**, **val accuracy = 0.805**.
- Rationale: normalization keeps distances reasonable; higher γ sharpened the RBF, higher C reduced margin slack without overfitting the small subset.

## Task 5 — Final Model, Accuracy, and Confusion Matrix
- Final model: OvR SVM with RBF kernel, C=5.0, γ=0.005.
- Test accuracy: **0.850**.
- Confusion matrix:
  - Generated via `confusion_matrix` and `ConfusionMatrixDisplay`.
  - Axes labeled with class names (`T-shirt/top, Trouser, …`), tick labels rotated vertical, counts annotated (`fmt='d'`), and colorbar shown to keep the figure readable and accessible.
  - Interpretation (qualitative): strongest performance on easily separable classes (e.g., Trouser, Sandal), more confusion between visually similar classes (e.g., Shirt vs T-shirt/Coat).