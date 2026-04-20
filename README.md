[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/4CHMIixr)

# Clinical Claim Verification and Uncertainty Reasoning from Chest X-ray Images

**CS6140 Machine Learning — Final Project**
**Khoury College of Computer Sciences, Northeastern University**

| Name | Role |
|------|------|
| Nishaanth Madathukulam Senthilkumar | Project Lead, Modeling, Evaluation, Report Writing |

**Overleaf Report:** https://www.overleaf.com/project/69c01d795803f04b662210cb

**Dataset:** https://stanfordmlgroup.github.io/competitions/chexpert

---

## Overview

Given a chest X-ray image and a clinical statement (e.g., *"Pleural effusion is present."*),
this project trains a model to predict whether the claim is **Supported**, **Refuted**, or **Uncertain**.
We construct 849,822 (image, claim, label) triples from the CheXpert dataset and evaluate
two models: a scikit-learn baseline and a deep Vision-Language Model (VLM).

---

## Repository Structure

```
final-project-nishaanth/
│
├── src/
│   ├── dataset.py              # Data loading, augmentation, DataLoader factory
│   ├── baseline.py             # ResNet50 + TF-IDF + Logistic Regression
│   ├── model.py                # VLM: ResNet50 + BioBERT + Cross-Attention fusion
│   ├── train.py                # 2-stage training loop with early stopping
│   ├── evaluate.py             # Accuracy, Macro-F1, AUROC, ECE + plots
│   └── eda.py                  # Exploratory data analysis figures
│
├── report/
│   ├── main.tex                # ICML 2026 format paper
│   ├── references.bib          # Bibliography
│   └── figures/
│       ├── fig4_sample_images.png    # Sample X-rays by label
│       ├── fig2_missingness.png      # Label composition per finding
│       ├── training_history.png      # Loss + F1 curves (2-stage)
│       └── confusion_matrix.png      # Test set confusion matrix
│
├── outputs/
│   ├── baseline/
│   │   └── confusion_matrix.png
│   ├── advanced/
│   │   ├── confusion_matrix.png
│   │   ├── training_history.png
│   │   ├── metrics.json
│   │   └── history.json
│   └── eda/
│       ├── fig1_label_distribution.png
│       ├── fig2_missingness.png
│       ├── fig3_demographics.png
│       ├── fig4_sample_images.png
│       ├── fig5_cooccurrence.png
│       └── table1_stats.csv
│
├── data/                       # Git-ignored — see Data Setup
│   └── chexpert/
│       └── CheXpert-v1.0-small/    # Raw images — download separately
│
├── presentation/               # Final presentation slides
│
├── main.py                     # Runs full advanced VLM pipeline end-to-end
├── generate_triples.py         # Builds (image, claim, label) triples
├── plot_history.py             # Regenerates training history figure
├── requirements.txt            # Python dependencies
├── README.md
└── .gitignore
```

---

## Environment Setup

```bash
conda create -n pyass python=3.10
conda activate pyass
pip install -r requirements.txt
```

**`requirements.txt`:**
```
torch
torchvision
transformers
pandas
scikit-learn
tqdm
matplotlib
seaborn
joblib
Pillow
numpy
```

---

## Data Setup

1. Download **CheXpert (small)** from:
   https://stanfordmlgroup.github.io/competitions/chexpert
2. Place at: `data/chexpert/CheXpert-v1.0-small/`
3. Generate triples:
```bash
python generate_triples.py
```
This produces `data/chexpert/claims_all.csv` — 849,822 triples across 14 findings.

---

## How to Reproduce Results

### Step 1 — EDA
```bash
python src/eda.py
# Outputs saved to outputs/eda/
```

### Step 2 — Baseline
```bash
python src/baseline.py
# Outputs saved to outputs/baseline/
```

### Step 3 — Advanced VLM
```bash
python main.py
# Outputs saved to outputs/advanced/
```

### Step 4 — Regenerate Figures
```bash
python plot_history.py
# Regenerates training_history.png with stage annotations
```

---

## Results

| Model | Accuracy | Macro-F1 | AUROC | ECE |
|-------|----------|----------|-------|-----|
| Baseline (Logistic Regression) | 0.651 | 0.651 | — | — |
| Advanced VLM | 0.771 | 0.722 | 0.891 | 0.049 |

### Baseline Per-Class Results

| Class | Precision | Recall | F1 |
|-------|-----------|--------|----|
| Refuted | 0.67 | 0.68 | 0.68 |
| Supported | 0.66 | 0.63 | 0.64 |
| Uncertain | 0.62 | 0.64 | 0.63 |

### Advanced VLM Per-Class Results

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Refuted | 0.73 | 0.77 | 0.75 | 29,142 |
| Supported | 0.87 | 0.81 | 0.84 | 77,339 |
| Uncertain | 0.53 | 0.63 | 0.58 | 20,993 |

---

## Submission Tags

| Deliverable | Due Date | Tag Name | Canvas Link |
|------------|----------|----------|-------------|
| Group Formation + Updated Proposal | 3/17 | `v1-group-proposal` | [Submit](https://northeastern.instructure.com/courses/246158/assignments/3109556) |
| Update 1: Literature Review | 3/29 | `v2-lit-review` | [Submit](https://northeastern.instructure.com/courses/246158/assignments/3109560) |
| Update 2: Data & Formal Definitions | 4/5 | `v3-data-methods` | [Submit](https://northeastern.instructure.com/courses/246158/assignments/3109561) |
| Update 3: Baseline Results | 4/12 | `v4-baseline` | [Submit](https://northeastern.instructure.com/courses/246158/assignments/3109562) |
| Final Presentation (recorded) | 4/19 | `v5-presentation` | [Submit](https://northeastern.instructure.com/courses/246158/assignments/3109564) |
| Final Presentation (live) | 4/22 | `v5-presentation` | [Submit](https://northeastern.instructure.com/courses/246158/assignments/3109566) |
| Final Written Report | 4/22 | `v6-final` | [Submit](https://northeastern.instructure.com/courses/246158/assignments/3109565) |

---

## Notes

Files excluded from git via `.gitignore`:
- `data/chexpert/CheXpert-v1.0-small/` — too large, download separately
- `data/chexpert/claims_all.csv` — regenerate via `generate_triples.py`
- `outputs/advanced/best_model.pt` — regenerate via `main.py`
- `__pycache__/`, `*.pyc`, `*.Zone.Identifier`
