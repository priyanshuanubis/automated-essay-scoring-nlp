# Automated Essay Scoring (AES 2.0) — Technical Report

## 1. Executive Summary
This project builds a reproducible, leak-free NLP pipeline for the **Learning Agency Lab — Automated Essay Scoring 2.0** dataset (`n = 17,307` training essays scored on an integer `1–6` scale). Starting from an interpretable linear baseline on engineered stylometric features (`QWK = 0.7328`), progressing through high-dimensional word and character n-gram TF-IDF Ridge models (`QWK = 0.7839`), and combining those out-of-fold representations with **LightGBM** (`0.8175`) and **CatBoost** (`0.8180`), a convex **Weighted Ensemble** achieves **5-fold Stratified CV QWK = 0.8182** (RMSE = `0.5549`, MAE = `0.4321`) using nested out-of-fold Powell threshold optimization.

---

## 2. Dataset & Validation Strategy
- **Training corpus:** `17,307` essays with zero missing values. Essay character length ranges from `712` to `20,459` (median `1,924`, mean `2,071.6`).
- **Score distribution (`1–6`):**
  - Score 1: `1,252` (`7.23%`)
  - Score 2: `4,723` (`27.29%`)
  - Score 3: `6,280` (`36.29%`)
  - Score 4: `3,926` (`22.68%`)
  - Score 5: `970` (`5.60%`)
  - Score 6: `156` (`0.90%`)
- **Validation scheme:** 5-fold `StratifiedKFold(shuffle=True, random_state=42)` stratified on the discrete `1–6` score.
- **Primary metric:** **Quadratic Weighted Kappa (QWK)**, reported alongside **RMSE** and **MAE**. To prevent threshold overfitting, continuous-to-discrete cutoffs are evaluated via **nested out-of-fold optimization**: for each validation fold, Powell's derivative-free optimizer (`scipy.optimize.minimize`) fits thresholds strictly on the other 4 folds before scoring the held-out fold.

---

## 3. Text Preprocessing & Feature Engineering
1. **Text Normalization (`src/preprocessing.py`):**
   - Replaces non-breaking/zero-width spaces (`\u00a0`, `\u200b`, etc.), normalizes smart quotes and dashes, and provides both a paragraph-preserving cleaner (for structural features) and a flattened whitespace cleaner (for TF-IDF).
2. **Stylometric & Readability Features (`38` features, `src/features.py`):**
   - *Length & structure:* character count (with/without spaces), word count, sentence count, paragraph count, average paragraph length.
   - *Word & sentence statistics:* mean/std/max word length, mean/std/max sentence length in words, mean sentence length in characters.
   - *Lexical diversity:* unique word count, Type-Token Ratio (TTR), Root TTR (Guiraud's index), hapax legomena count & ratio, long-word (`>=7` chars) & short-word (`<=3` chars) ratios, titlecase/uppercase ratios, digit count.
   - *Punctuation:* counts and ratios for commas, periods, question marks, exclamation marks, semicolons, colons, and quotes.
   - *Readability indices:* Flesch-Kincaid Grade Level, Flesch Reading Ease, Automated Readability Index (ARI), and Coleman-Liau Index (computed with a deterministic vowel-group syllable estimator, requiring no external corpus downloads).
3. **Leak-Free OOF TF-IDF + SVD Meta-Features (`35` features, `src/features.py`):**
   - Inside each CV fold, we fit word TF-IDF (`1–2` n-grams, `max_features=25,000`, `sublinear_tf=True`) and character-boundary TF-IDF (`char_wb` `3–5` n-grams, `max_features=25,000`).
   - Three `Ridge` regressors (word-only, char-only, stacked word+char) generate out-of-fold predictions (`oof_ridge_word`, `oof_ridge_char`, `oof_ridge_combined`), plus `32` `TruncatedSVD` components on word TF-IDF — yielding `73` total features for tree models.

---

## 4. Modeling Progression & Results

| Model | Rounded QWK | Optimized QWK (Nested OOF) | RMSE | MAE |
|---|---:|---:|---:|---:|
| Stylometric + Ridge (38 features) | 0.7005 | 0.7328 | 0.6776 | 0.5218 |
| TF-IDF (Word+Char) + Ridge | 0.7382 | 0.7839 | 0.6122 | 0.4852 |
| LightGBM (73 features) | 0.8031 | 0.8175 | 0.5562 | 0.4308 |
| CatBoost (73 features) | 0.8035 | 0.8180 | 0.5570 | 0.4364 |
| **Weighted Ensemble (LGBM 0.518 + CatBoost 0.482)** | **0.8043** | **0.8182** | **0.5549** | **0.4321** |

- **Ensemble weights (SLSQP minimizing OOF RMSE):** `LightGBM = 0.5178`, `CatBoost = 0.4822`, `TF-IDF Ridge = 0.0000` (since LightGBM and CatBoost already ingest the OOF Ridge predictions as features).
- **Final OOF Thresholds:** `[1.7550, 2.5833, 3.3995, 4.2078, 5.0785]`.

---

## 5. Feature Importance & Error Analysis

### Top Signal Drivers
LightGBM mean gain importance across 5 folds highlights:
1. `oof_ridge_combined` (`77,171.9`), `oof_ridge_word` (`15,565.3`), and `oof_ridge_char` (`6,989.6`) — lexical and character n-gram signals dominate essay quality estimation.
2. Structural & length features: `char_count_no_space` (`3,365.0`), `char_count` (`2,431.2`), `paragraph_count` (`1,993.0`), `avg_paragraph_len_words` (`1,252.9`), `long_word_count` (`961.1`), `hapax_ratio` (`809.9`), and `type_token_ratio` (`723.6`), followed by `TruncatedSVD` topic components.

### Per-Score Residual & Accuracy Breakdown (Best Ensemble OOF)

| True Score | Count | Mean Pred | Mean Bias | MAE | Exact Acc | Within-1 Acc |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,252 | 1.738 | +0.738 | 0.739 | 57.7% | 95.4% |
| 2 | 4,723 | 2.222 | +0.222 | 0.373 | 68.2% | 98.6% |
| 3 | 6,280 | 2.961 | -0.039 | 0.385 | 60.7% | 98.6% |
| 4 | 3,926 | 3.728 | -0.272 | 0.429 | 63.4% | 98.8% |
| 5 | 970 | 4.488 | -0.512 | 0.556 | 65.6% | 99.5% |
| 6 | 156 | 5.050 | -0.950 | 0.950 | 50.6% | 96.8% |

**Key Diagnostic Insights:**
- **Regression-to-the-mean on extremes:** Continuous RMSE regression pulls predictions inward at the tails (`+0.738` bias on score 1; `-0.950` bias on score 6). Shifting cutoffs from `[1.5, 2.5, 3.5, 4.5, 5.5]` to `[1.755, 2.583, 3.400, 4.208, 5.079]` directly corrects this compression and boosts QWK by `+0.0139`.
- **High ordinal consistency:** Across all 6 score tiers, **95.4% to 99.5%** of predictions fall within `±1` point of the human score.
- **Residual failure modes:** The largest absolute errors occur on unusually long but repetitive/off-topic essays (where length/TF-IDF features over-predict) or concise, well-argued essays lacking surface length cues.

---

## 6. Future Improvements
- **Fine-tuned DeBERTa-v3-base/large:** Adding out-of-fold predictions from a pretrained transformer encoder (with 512–1024 token windowing) into the GBDT/blending stack typically pushes AES 2.0 QWK from ~`0.818` into the `0.83–0.84+` range.
- **Prompt/topic clustering:** Inferring latent prompt clusters via unsupervised topic modeling or K-Means on SVD embeddings to normalize length and vocabulary features per prompt.
