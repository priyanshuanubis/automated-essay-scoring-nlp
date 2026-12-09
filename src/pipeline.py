"""End-to-end reproducible CLI pipeline for Automated Essay Scoring."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.config import PipelineConfig
from src.data import load_competition_data, make_stratified_folds
from src.features import TfidfOOFExtractor, extract_stylometric_features
from src.metrics import apply_thresholds, evaluate_predictions
from src.models import (
    ModelOutput,
    optimize_blend_weights,
    run_catboost_cv,
    run_lgbm_cv,
    run_stylometric_ridge_cv,
    save_submission,
)


def _save_diagnostic_plots(
    y_true: np.ndarray,
    best_oof_cont: np.ndarray,
    best_oof_disc: np.ndarray,
    cv_df: pd.DataFrame,
    fi_df: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Generate clean summary figures for reporting and inspection."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. CV Progression Bar Chart
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(cv_df))
    width = 0.36
    ax.bar(x - width / 2, cv_df["qwk_rounded"], width, label="Rounded QWK", color="#7aa6c2")
    ax.bar(
        x + width / 2,
        cv_df["qwk_optimized"],
        width,
        label="Threshold-Optimized QWK (Nested OOF)",
        color="#1f5a8a",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(cv_df["model"], rotation=15, ha="right")
    ax.set_ylabel("Quadratic Weighted Kappa (QWK)")
    ax.set_title("5-Fold Stratified CV Progression")
    ax.set_ylim(max(0.0, float(cv_df["qwk_rounded"].min()) - 0.08), min(1.0, float(cv_df["qwk_optimized"].max()) + 0.05))
    ax.legend()
    plt.tight_layout()
    fig.savefig(figures_dir / "cv_progression.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix (Normalized by True Score)
    cm = confusion_matrix(y_true, best_oof_disc, labels=[1, 2, 3, 4, 5, 6], normalize="true")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=[1, 2, 3, 4, 5, 6],
        yticklabels=[1, 2, 3, 4, 5, 6],
        ax=ax,
    )
    ax.set_xlabel("Predicted Score")
    ax.set_ylabel("True Score")
    ax.set_title("Row-Normalized OOF Confusion Matrix (Best Ensemble)")
    plt.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 3. Top Feature Importances
    top_fi = fi_df.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    ax.barh(top_fi["feature"], top_fi["importance"], color="#2b6cb0")
    ax.set_xlabel("Mean Gain Importance across Folds")
    ax.set_title("Top 20 LightGBM Features")
    plt.tight_layout()
    fig.savefig(figures_dir / "top_features.png", dpi=150)
    plt.close(fig)

    # 4. Residual Distribution by True Score
    residuals = best_oof_cont - y_true
    res_df = pd.DataFrame({"true_score": y_true, "residual": residuals})
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.boxplot(data=res_df, x="true_score", y="residual", color="#63b3ed", ax=ax)
    ax.axhline(0.0, color="#c53030", linestyle="--", linewidth=1.2)
    ax.set_xlabel("True Essay Score")
    ax.set_ylabel("Residual (Predicted - True)")
    ax.set_title("OOF Continuous Residuals by True Score")
    plt.tight_layout()
    fig.savefig(figures_dir / "residuals_by_score.png", dpi=150)
    plt.close(fig)


def run_pipeline(cfg: PipelineConfig) -> dict[str, object]:
    """Execute full data loading, feature engineering, CV modeling, and reporting."""
    t0 = time.perf_counter()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Loading dataset from: {cfg.data_path}")
    train_df, test_df, _ = load_competition_data(cfg.data_path)
    folds = make_stratified_folds(
        train_df, n_splits=cfg.n_splits, random_state=cfg.random_state
    ).to_numpy()
    y_train = train_df["score"].to_numpy(dtype=int)
    print(f"      Train: {train_df.shape}, Test: {test_df.shape}, Folds: {cfg.n_splits}")

    print("[2/6] Extracting stylometric & readability features...")
    x_stylo_train = extract_stylometric_features(train_df)
    x_stylo_test = extract_stylometric_features(test_df)
    print(f"      Stylometric feature count: {x_stylo_train.shape[1]}")

    print("[3/6] Computing leak-free OOF TF-IDF Ridge & SVD features...")
    tfidf_extractor = TfidfOOFExtractor(
        word_max_features=cfg.word_max_features,
        char_max_features=cfg.char_max_features,
        svd_components=cfg.svd_components,
        ridge_alpha_word=cfg.ridge_alpha_word,
        ridge_alpha_char=cfg.ridge_alpha_char,
        random_state=cfg.random_state,
    )
    oof_tfidf_df, test_tfidf_df = tfidf_extractor.fit_transform_oof(
        train_df["full_text"], y_train, folds, test_df["full_text"]
    )
    x_full_train = pd.concat([x_stylo_train, oof_tfidf_df], axis=1)
    x_full_test = pd.concat([x_stylo_test, test_tfidf_df], axis=1)
    print(f"      Combined feature matrix: {x_full_train.shape}")

    print("[4/6] Training model progression across 5-fold CV...")
    outputs: list[ModelOutput] = []

    # Baseline 0: Stylometric + Ridge
    out_stylo_ridge = run_stylometric_ridge_cv(
        x_stylo_train, y_train, folds, x_stylo_test, alpha=10.0
    )
    outputs.append(out_stylo_ridge)

    # Baseline 1: TF-IDF (Word + Char) + Ridge (already computed leak-free OOF)
    out_tfidf_ridge = ModelOutput(
        name="TF-IDF (Word+Char) + Ridge",
        oof_preds=oof_tfidf_df["oof_ridge_combined"].to_numpy(),
        test_preds=test_tfidf_df["oof_ridge_combined"].to_numpy(),
    )
    outputs.append(out_tfidf_ridge)

    # Model 2: LightGBM on combined features
    out_lgbm = run_lgbm_cv(
        x_full_train, y_train, folds, x_full_test, params=cfg.lgb_params
    )
    outputs.append(out_lgbm)

    # Model 3: CatBoost on combined features
    out_cat = run_catboost_cv(
        x_full_train, y_train, folds, x_full_test, params=cfg.catboost_params
    )
    outputs.append(out_cat)

    # Model 4: Optimal Convex Blend (TF-IDF Ridge + LightGBM + CatBoost)
    blend_candidates = [
        out_tfidf_ridge.oof_preds,
        out_lgbm.oof_preds,
        out_cat.oof_preds,
    ]
    blend_weights = optimize_blend_weights(blend_candidates, y_train)
    blend_oof = (
        blend_weights[0] * out_tfidf_ridge.oof_preds
        + blend_weights[1] * out_lgbm.oof_preds
        + blend_weights[2] * out_cat.oof_preds
    )
    blend_test = (
        blend_weights[0] * out_tfidf_ridge.test_preds
        + blend_weights[1] * out_lgbm.test_preds
        + blend_weights[2] * out_cat.test_preds
    )
    out_blend = ModelOutput(
        name="Weighted Ensemble (Ridge+LGBM+CatBoost)",
        oof_preds=blend_oof,
        test_preds=blend_test,
    )
    outputs.append(out_blend)

    print("[5/6] Evaluating metrics and optimizing ordinal thresholds...")
    cv_rows = []
    best_thresholds = np.array(cfg.initial_thresholds)
    for out in outputs:
        report, thresholds = evaluate_predictions(
            y_train, out.oof_preds, folds=folds, method=cfg.threshold_method
        )
        row = {"model": out.name, **report.to_dict()}
        cv_rows.append(row)
        if out.name == out_blend.name:
            best_thresholds = thresholds

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(cfg.output_dir / "cv_results.csv", index=False)

    # Save OOF predictions for notebook residual analysis
    oof_export = pd.DataFrame(
        {
            "essay_id": train_df["essay_id"],
            "fold": folds,
            "score": y_train,
            "pred_stylo_ridge": out_stylo_ridge.oof_preds,
            "pred_tfidf_ridge": out_tfidf_ridge.oof_preds,
            "pred_lgbm": out_lgbm.oof_preds,
            "pred_catboost": out_cat.oof_preds,
            "pred_ensemble": out_blend.oof_preds,
            "pred_ensemble_discrete": apply_thresholds(
                out_blend.oof_preds, best_thresholds
            ),
        }
    )
    oof_export.to_csv(cfg.output_dir / "oof_predictions.csv", index=False)

    if out_lgbm.feature_importance is not None:
        out_lgbm.feature_importance.to_csv(
            cfg.output_dir / "feature_importance_lgbm.csv", index=False
        )

    # Save submission
    test_discrete = apply_thresholds(out_blend.test_preds, best_thresholds)
    sub_path = save_submission(test_df, test_discrete, cfg.output_dir / "submission.csv")

    # Save summary metadata JSON
    summary_meta = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_splits": int(cfg.n_splits),
        "n_stylometric_features": int(x_stylo_train.shape[1]),
        "n_total_features": int(x_full_train.shape[1]),
        "blend_weights": {
            "tfidf_ridge": round(float(blend_weights[0]), 4),
            "lgbm": round(float(blend_weights[1]), 4),
            "catboost": round(float(blend_weights[2]), 4),
        },
        "optimized_thresholds": [round(float(t), 4) for t in best_thresholds],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (cfg.output_dir / "run_summary.json").write_text(
        json.dumps(summary_meta, indent=2), encoding="utf-8"
    )

    print("[6/6] Generating diagnostic plots...")
    _save_diagnostic_plots(
        y_true=y_train,
        best_oof_cont=out_blend.oof_preds,
        best_oof_disc=oof_export["pred_ensemble_discrete"].to_numpy(),
        cv_df=cv_df,
        fi_df=out_lgbm.feature_importance
        if out_lgbm.feature_importance is not None
        else pd.DataFrame(columns=["feature", "importance"]),
        figures_dir=cfg.output_dir / "figures",
    )

    print("\n=== 5-Fold Cross-Validation Summary ===")
    print(cv_df.to_string(index=False))
    print(f"\nBlend weights (Ridge, LGBM, CatBoost): {summary_meta['blend_weights']}")
    print(f"Optimized thresholds: {summary_meta['optimized_thresholds']}")
    print(f"Submission saved to: {sub_path}")
    print(f"Total runtime: {summary_meta['elapsed_seconds']}s")
    return summary_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Automated Essay Scoring 2.0 NLP pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=".",
        help="Path to directory with train.csv/test.csv or a .zip archive.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to write CV metrics, OOF predictions, plots, and submission.",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of StratifiedKFold splits.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig(
        data_path=Path(args.data_path),
        output_dir=Path(args.output_dir),
        n_splits=args.n_splits,
        random_state=args.seed,
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
