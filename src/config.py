"""Central configuration for the Automated Essay Scoring pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PipelineConfig:
    """Configuration for data loading, cross-validation, features, and models."""

    data_path: Path = Path(".")
    output_dir: Path = Path("outputs")
    n_splits: int = 5
    random_state: int = 42

    # TF-IDF + OOF text representation parameters
    word_max_features: int = 25000
    char_max_features: int = 25000
    svd_components: int = 32
    ridge_alpha_word: float = 3.0
    ridge_alpha_char: float = 3.0

    # LightGBM hyperparameters
    lgb_params: dict[str, Any] = field(
        default_factory=lambda: {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.04,
            "num_leaves": 31,
            "max_depth": 6,
            "min_child_samples": 30,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_alpha": 1.0,
            "reg_lambda": 2.0,
            "n_estimators": 1500,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
    )

    # CatBoost hyperparameters
    catboost_params: dict[str, Any] = field(
        default_factory=lambda: {
            "loss_function": "RMSE",
            "eval_metric": "RMSE",
            "iterations": 1500,
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 5.0,
            "random_seed": 42,
            "verbose": 0,
            "thread_count": -1,
            "allow_writing_files": False,
        }
    )

    # Threshold optimization
    threshold_method: str = "Powell"
    initial_thresholds: tuple[float, ...] = (1.5, 2.5, 3.5, 4.5, 5.5)
