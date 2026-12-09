"""Evaluation metrics and threshold optimization for ordinal essay scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, root_mean_squared_error


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred_int: np.ndarray) -> float:
    """Compute Quadratic Weighted Kappa (QWK) on discrete 1-6 integer scores."""
    y_true_int = np.asarray(y_true, dtype=int)
    y_pred_clip = np.clip(np.asarray(y_pred_int, dtype=int), 1, 6)
    return float(cohen_kappa_score(y_true_int, y_pred_clip, weights="quadratic"))


def apply_thresholds(
    y_pred: np.ndarray, thresholds: Sequence[float] = (1.5, 2.5, 3.5, 4.5, 5.5)
) -> np.ndarray:
    """Map continuous predictions to discrete integer grades {1, 2, 3, 4, 5, 6}."""
    sorted_t = np.sort(np.asarray(thresholds, dtype=float))
    # np.digitize returns 0..5; +1 shifts to 1..6
    return np.digitize(np.asarray(y_pred, dtype=float), sorted_t) + 1


@dataclass
class MetricReport:
    """Summary of regression and discrete ordinal agreement metrics."""

    qwk_rounded: float
    qwk_optimized: float
    rmse: float
    mae: float

    def to_dict(self) -> dict[str, float]:
        return {
            "qwk_rounded": self.qwk_rounded,
            "qwk_optimized": self.qwk_optimized,
            "rmse": self.rmse,
            "mae": self.mae,
        }


class ThresholdOptimizer:
    """Optimize continuous-to-discrete score cutoffs to maximize QWK."""

    def __init__(
        self,
        initial_thresholds: Sequence[float] = (1.5, 2.5, 3.5, 4.5, 5.5),
        method: str = "Powell",
    ) -> None:
        self.initial_thresholds = np.asarray(initial_thresholds, dtype=float)
        self.method = method
        self.thresholds_: np.ndarray = self.initial_thresholds.copy()

    def fit(self, y_true: np.ndarray, y_pred: np.ndarray) -> "ThresholdOptimizer":
        """Fit monotonically ordered thresholds maximizing QWK on (y_true, y_pred)."""
        y_true_arr = np.asarray(y_true, dtype=int)
        y_pred_arr = np.asarray(y_pred, dtype=float)

        def loss_fn(params: np.ndarray) -> float:
            # Enforce monotonicity via sorting inside objective
            preds_discrete = apply_thresholds(y_pred_arr, params)
            return -quadratic_weighted_kappa(y_true_arr, preds_discrete)

        best_thresholds = self.initial_thresholds.copy()
        best_qwk = quadratic_weighted_kappa(
            y_true_arr, apply_thresholds(y_pred_arr, best_thresholds)
        )

        # Evaluate standard midpoints plus quantile-aligned starts to avoid poor local minima
        starts = [self.initial_thresholds.copy()]
        quantiles = np.cumsum(np.bincount(y_true_arr, minlength=7)[1:6]) / len(y_true_arr)
        q_starts = np.quantile(y_pred_arr, quantiles)
        starts.append(q_starts)

        for x0 in starts:
            res = minimize(
                loss_fn,
                x0=x0,
                method=self.method,
                options={"maxiter": 2000},
            )
            candidate = np.sort(res.x)
            score = quadratic_weighted_kappa(
                y_true_arr, apply_thresholds(y_pred_arr, candidate)
            )
            if score > best_qwk:
                best_qwk = score
                best_thresholds = candidate

        self.thresholds_ = best_thresholds
        return self

    def predict(self, y_pred: np.ndarray) -> np.ndarray:
        """Apply fitted thresholds to continuous predictions."""
        return apply_thresholds(y_pred, self.thresholds_)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    folds: np.ndarray | None = None,
    method: str = "Powell",
) -> tuple[MetricReport, np.ndarray]:
    """Compute RMSE, MAE, rounded QWK, and out-of-fold optimized QWK.

    When `folds` is provided, thresholds for each fold's validation predictions are
    fit strictly on the remaining training folds (nested OOF threshold evaluation)
    to prevent threshold overfitting, and the final returned thresholds are fit on
    the full OOF array for test-time inference.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    rmse_val = float(root_mean_squared_error(y_true_arr, y_pred_arr))
    mae_val = float(mean_absolute_error(y_true_arr, y_pred_arr))
    qwk_round = quadratic_weighted_kappa(
        y_true_arr, apply_thresholds(y_pred_arr, (1.5, 2.5, 3.5, 4.5, 5.5))
    )

    if folds is not None:
        oof_discrete = np.empty_like(y_true_arr)
        folds_arr = np.asarray(folds)
        for fold in np.unique(folds_arr):
            tr_mask = folds_arr != fold
            va_mask = folds_arr == fold
            opt = ThresholdOptimizer(method=method).fit(
                y_true_arr[tr_mask], y_pred_arr[tr_mask]
            )
            oof_discrete[va_mask] = opt.predict(y_pred_arr[va_mask])
        qwk_opt = quadratic_weighted_kappa(y_true_arr, oof_discrete)
    else:
        opt = ThresholdOptimizer(method=method).fit(y_true_arr, y_pred_arr)
        qwk_opt = quadratic_weighted_kappa(y_true_arr, opt.predict(y_pred_arr))

    final_opt = ThresholdOptimizer(method=method).fit(y_true_arr, y_pred_arr)
    report = MetricReport(
        qwk_rounded=qwk_round,
        qwk_optimized=qwk_opt,
        rmse=rmse_val,
        mae=mae_val,
    )
    return report, final_opt.thresholds_
