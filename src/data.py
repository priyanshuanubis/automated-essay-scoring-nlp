"""Dataset loading and validation utilities for AES 2.0."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import StratifiedKFold


REQUIRED_TRAIN_COLS = ("essay_id", "full_text", "score")
REQUIRED_TEST_COLS = ("essay_id", "full_text")


def resolve_data_path(data_path: str | Path | None = None) -> Path:
    """Resolve dataset directory or zip path from argument, env var, or CWD."""
    if data_path is not None:
        return Path(data_path)
    env_path = os.environ.get("AES_DATA_PATH")
    if env_path:
        return Path(env_path)
    return Path(".")


def _read_csv_from_zip(zf: zipfile.ZipFile, filename: str) -> pd.DataFrame:
    """Read a CSV file by basename from anywhere inside a zip archive."""
    matches = [name for name in zf.namelist() if Path(name).name == filename]
    if not matches:
        raise FileNotFoundError(f"Could not find '{filename}' inside zip archive.")
    with zf.open(matches[0]) as handle:
        return pd.read_csv(handle)


def load_competition_data(
    data_path: str | Path | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Load train.csv, test.csv, and optional sample_submission.csv.

    Supports either a directory containing the CSV files or a `.zip` archive.
    """
    resolved = resolve_data_path(data_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Data path does not exist: {resolved}")

    if resolved.is_file() and resolved.suffix.lower() == ".zip":
        with zipfile.ZipFile(resolved, "r") as zf:
            train_df = _read_csv_from_zip(zf, "train.csv")
            test_df = _read_csv_from_zip(zf, "test.csv")
            try:
                sample_sub = _read_csv_from_zip(zf, "sample_submission.csv")
            except FileNotFoundError:
                sample_sub = None
    elif resolved.is_dir():
        train_file = resolved / "train.csv"
        test_file = resolved / "test.csv"
        if not train_file.exists() or not test_file.exists():
            raise FileNotFoundError(
                f"Expected train.csv and test.csv in directory: {resolved}"
            )
        train_df = pd.read_csv(train_file)
        test_df = pd.read_csv(test_file)
        sub_file = resolved / "sample_submission.csv"
        sample_sub = pd.read_csv(sub_file) if sub_file.exists() else None
    else:
        raise ValueError(
            f"Unsupported data_path '{resolved}'. Provide a directory or .zip file."
        )

    _validate_dataframes(train_df, test_df)
    return train_df, test_df, sample_sub


def _validate_dataframes(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Validate required columns, non-empty text, and score bounds."""
    missing_train = set(REQUIRED_TRAIN_COLS) - set(train_df.columns)
    missing_test = set(REQUIRED_TEST_COLS) - set(test_df.columns)
    if missing_train:
        raise ValueError(f"train.csv missing required columns: {sorted(missing_train)}")
    if missing_test:
        raise ValueError(f"test.csv missing required columns: {sorted(missing_test)}")

    if train_df["full_text"].isna().any() or test_df["full_text"].isna().any():
        raise ValueError("Found missing values in 'full_text'.")

    scores = train_df["score"]
    if not scores.between(1, 6).all():
        raise ValueError("Training scores must lie in the integer range [1, 6].")


def make_stratified_folds(
    train_df: pd.DataFrame, n_splits: int = 5, random_state: int = 42
) -> pd.Series:
    """Assign deterministic StratifiedKFold indices based on discrete essay scores."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = pd.Series(-1, index=train_df.index, dtype=int)
    for fold, (_, val_idx) in enumerate(skf.split(train_df, train_df["score"])):
        folds.iloc[val_idx] = fold
    return folds
