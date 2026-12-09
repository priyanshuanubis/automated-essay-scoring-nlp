# Automated Essay Scoring (AES 2.0) — NLP Pipeline

A clean, reproducible, end-to-end NLP project for the **Learning Agency Lab — Automated Essay Scoring 2.0** competition (`1–6` ordinal essay scoring), featuring a modular `src/` package, 5-fold Stratified Cross-Validation optimizing **Quadratic Weighted Kappa (QWK)**, an executed Jupyter notebook with EDA and residual analysis, and a structured technical report.

---

## Repository Structure

```text
automated-essay-scoring-nlp/
├── notebooks/
│   └── aes_nlp_pipeline.ipynb   # Executed EDA, CV progression, & residual analysis
├── src/
│   ├── __init__.py
│   ├── config.py                # Central PipelineConfig dataclass & hyperparameters
│   ├── data.py                  # Directory / .zip dataset loader & StratifiedKFold
│   ├── preprocessing.py         # Unicode/whitespace cleaning & paragraph preservation
│   ├── features.py              # 38 stylometric/readability + 35 OOF TF-IDF/SVD features
│   ├── metrics.py               # QWK, RMSE, MAE, & nested OOF Powell ThresholdOptimizer
│   ├── models.py                # Ridge, LightGBM, CatBoost, & SLSQP ensemble blending
│   └── pipeline.py              # End-to-end CLI entrypoint
├── .gitignore                   # Excludes raw CSVs/zips and generated outputs/
├── README.md
├── report.md                    # Technical summary report with observed CV & error analysis
├── requirements.txt
└── sample_submission.csv
```

---

## Setup & Installation

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Place `train.csv`, `test.csv`, and `sample_submission.csv` (or the competition `.zip` archive) in the repository root, or pass `--data-path` / set `AES_DATA_PATH`.

---

## Usage

### 1. Run the End-to-End Pipeline
```bash
python -m src.pipeline --data-path . --output-dir outputs --n-splits 5 --seed 42
```
You can also point `--data-path` directly to a `.zip` archive:
```bash
python -m src.pipeline --data-path path/to/learning-agency-lab-automated-essay-scoring-2.zip
```

Generated artifacts in `outputs/`:
- `cv_results.csv` — 5-fold CV table (Rounded QWK, Nested OOF Optimized QWK, RMSE, MAE)
- `oof_predictions.csv` — Out-of-fold predictions for all models
- `feature_importance_lgbm.csv` — Mean gain importances across folds
- `submission.csv` — Discrete `1–6` test predictions
- `run_summary.json` — Blend weights, optimized thresholds, and runtime metadata
- `figures/` — Diagnostic PNG plots (`cv_progression.png`, `confusion_matrix.png`, `top_features.png`, `residuals_by_score.png`)

### 2. Execute the Analysis Notebook
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/aes_nlp_pipeline.ipynb
```

---

## 5-Fold Stratified CV Results

| Model | Rounded QWK | Optimized QWK (Nested OOF) | RMSE | MAE |
|---|---:|---:|---:|---:|
| Stylometric + Ridge | 0.7005 | 0.7328 | 0.6776 | 0.5218 |
| TF-IDF (Word+Char) + Ridge | 0.7382 | 0.7839 | 0.6122 | 0.4852 |
| LightGBM (Stylo + SVD + OOF TF-IDF) | 0.8031 | 0.8175 | 0.5562 | 0.4308 |
| CatBoost (Stylo + SVD + OOF TF-IDF) | 0.8035 | 0.8180 | 0.5570 | 0.4364 |
| **Weighted Ensemble (LGBM + CatBoost)** | **0.8043** | **0.8182** | **0.5549** | **0.4321** |

See [report.md](report.md) for detailed feature importance, per-score bias, and residual analysis.

---

## Git Packaging Note
Raw competition files (`train.csv`, `test.csv`, `*.zip`) and generated `outputs/` are excluded via `.gitignore` so the repository stays lightweight when pushed to Git.
