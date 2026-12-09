"""Model training, cross-validation, ensembling, and submission utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


@dataclass
class ModelOutput:
    """Container for OOF predictions, test predictions, and feature importances."""

    name: str
    oof_preds: np.ndarray
    test_preds: np.ndarray
    feature_importance: pd.DataFrame | None = None


def run_stylometric_ridge_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    folds: np.ndarray,
    X_test: pd.DataFrame,
    alpha: float = 10.0,
) -> ModelOutput:
    """Train an interpretable StandardScaler + Ridge baseline on stylometric features."""
    oof = np.zeros(len(X_train), dtype=float)
    test_preds = np.zeros(len(X_test), dtype=float)
    unique_folds = np.sort(np.unique(folds))
    n_folds = len(unique_folds)
    coefs = np.zeros(X_train.shape[1], dtype=float)

    for fold in unique_folds:
        tr_idx = folds != fold
        va_idx = folds == fold

        scaler = StandardScaler()
        x_tr = scaler.fit_transform(X_train.loc[tr_idx])
        x_va = scaler.transform(X_train.loc[va_idx])
        x_te = scaler.transform(X_test)

        model = Ridge(alpha=alpha)
        model.fit(x_tr, y_train[tr_idx])
        oof[va_idx] = model.predict(x_va)
        test_preds += model.predict(x_te) / n_folds
        coefs += np.abs(model.coef_) / n_folds

    fi = pd.DataFrame(
        {"feature": X_train.columns, "importance": coefs}
    ).sort_values("importance", ascending=False)
    return ModelOutput(
        name="Stylometric + Ridge",
        oof_preds=oof,
        test_preds=test_preds,
        feature_importance=fi,
    )


def run_lgbm_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    folds: np.ndarray,
    X_test: pd.DataFrame,
    params: dict[str, Any],
) -> ModelOutput:
    """Train LightGBM Regressor with early stopping across CV folds."""
    oof = np.zeros(len(X_train), dtype=float)
    test_preds = np.zeros(len(X_test), dtype=float)
    unique_folds = np.sort(np.unique(folds))
    n_folds = len(unique_folds)
    importances = np.zeros(X_train.shape[1], dtype=float)

    for fold in unique_folds:
        tr_idx = folds != fold
        va_idx = folds == fold

        fold_params = dict(params)
        fold_params["random_state"] = int(params.get("random_state", 42)) + int(fold)
        model = lgb.LGBMRegressor(**fold_params)
        model.fit(
            X_train.loc[tr_idx],
            y_train[tr_idx],
            eval_set=[(X_train.loc[va_idx], y_train[va_idx])],
            callbacks=[lgb.early_stopping(stopping_rounds=75, verbose=False)],
        )
        oof[va_idx] = model.predict(X_train.loc[va_idx])
        test_preds += model.predict(X_test) / n_folds
        importances += model.booster_.feature_importance(importance_type="gain") / n_folds

    fi = pd.DataFrame(
        {"feature": X_train.columns, "importance": importances}
    ).sort_values("importance", ascending=False)
    return ModelOutput(
        name="LightGBM (Stylo + SVD + OOF TF-IDF)",
        oof_preds=oof,
        test_preds=test_preds,
        feature_importance=fi,
    )


def run_catboost_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    folds: np.ndarray,
    X_test: pd.DataFrame,
    params: dict[str, Any],
) -> ModelOutput:
    """Train CatBoost Regressor with early stopping across CV folds."""
    oof = np.zeros(len(X_train), dtype=float)
    test_preds = np.zeros(len(X_test), dtype=float)
    unique_folds = np.sort(np.unique(folds))
    n_folds = len(unique_folds)
    importances = np.zeros(X_train.shape[1], dtype=float)

    for fold in unique_folds:
        tr_idx = folds != fold
        va_idx = folds == fold

        fold_params = dict(params)
        fold_params["random_seed"] = int(params.get("random_seed", 42)) + int(fold)
        model = CatBoostRegressor(**fold_params)
        model.fit(
            X_train.loc[tr_idx],
            y_train[tr_idx],
            eval_set=(X_train.loc[va_idx], y_train[va_idx]),
            early_stopping_rounds=75,
            verbose=False,
        )
        oof[va_idx] = model.predict(X_train.loc[va_idx])
        test_preds += model.predict(X_test) / n_folds
        importances += model.get_feature_importance() / n_folds

    fi = pd.DataFrame(
        {"feature": X_train.columns, "importance": importances}
    ).sort_values("importance", ascending=False)
    return ModelOutput(
        name="CatBoost (Stylo + SVD + OOF TF-IDF)",
        oof_preds=oof,
        test_preds=test_preds,
        feature_importance=fi,
    )


def optimize_blend_weights(
    oof_preds_list: list[np.ndarray], y_true: np.ndarray
) -> np.ndarray:
    """Find non-negative convex combination weights minimizing OOF RMSE."""
    n_models = len(oof_preds_list)
    pred_matrix = np.column_stack(oof_preds_list)
    y_arr = np.asarray(y_true, dtype=float)

    def objective(weights: np.ndarray) -> float:
        blended = pred_matrix @ weights
        return float(np.sqrt(np.mean((y_arr - blended) ** 2)))

    init_w = np.full(n_models, 1.0 / n_models)
    bounds = [(0.0, 1.0)] * n_models
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(
        objective,
        x0=init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    weights = np.clip(res.x, 0.0, 1.0)
    return weights / weights.sum()


def save_submission(
    test_df: pd.DataFrame, discrete_scores: np.ndarray, output_path: Path
) -> Path:
    """Write competition-formatted submission CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame(
        {
            "essay_id": test_df["essay_id"].values,
            "score": np.clip(np.asarray(discrete_scores, dtype=int), 1, 6),
        }
    )
    sub.to_csv(output_path, index=False)
    return output_path
