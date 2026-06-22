"""Data loading and preprocessing for MI complication prediction."""

from __future__ import annotations

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

from config import (
    ALL_FEATURES,
    COMPLICATIONS,
    INDEX_TO_FEATURE,
    RANDOM_STATE,
    TEST_SIZE,
    TIME_MOMENT_EXCLUSIONS,
    UCI_DATASET_ID,
)


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch features and complication targets from UCI repository."""
    dataset = fetch_ucirepo(id=UCI_DATASET_ID)
    features = dataset.data.features.copy()
    targets = dataset.data.targets.copy()
    return features, targets


def get_features_for_time_moment(time_moment: str) -> list[str]:
    """Return feature column names available at a given prediction time."""
    excluded = {
        INDEX_TO_FEATURE[idx]
        for idx in TIME_MOMENT_EXCLUSIONS[time_moment]
    }
    return [col for col in ALL_FEATURES if col not in excluded]


def _binarize_target(targets: pd.DataFrame, complication: str) -> pd.Series:
    """Convert complication labels to binary (0 = absent, 1 = present).

    LET_IS encodes cause-of-death codes (1-7); any non-zero value means
    lethal outcome occurred.
    """
    y = targets[complication].copy()
    if complication == "LET_IS":
        y = (y > 0).astype(int)
    else:
        y = y.astype(int)
    return y


def prepare_data(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    complication: str,
    time_moment: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Select features and target for the full dataset (no train/test split)."""
    feature_cols = get_features_for_time_moment(time_moment)
    X = features[feature_cols].copy()
    y = _binarize_target(targets, complication)

    mask = y.notna()
    X, y = X.loc[mask], y.loc[mask]
    X = X.dropna(axis=1, how="all")
    return X, y


def prepare_splits(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    complication: str,
    time_moment: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Select features, drop rows with missing target, and split train/test."""
    X, y = prepare_data(features, targets, complication, time_moment)

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_preprocessing_pipeline(model) -> Pipeline:
    """Impute missing values, scale features, then fit the classifier."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def summarize_dataset(features: pd.DataFrame, targets: pd.DataFrame) -> None:
    """Print dataset overview."""
    print(f"Patients: {len(features)}")
    print(f"Features: {features.shape[1]}")
    print(f"Complications: {len(COMPLICATIONS)}")
    print(f"Missing feature values: {features.isnull().sum().sum()}")
    print("\nComplication prevalence:")
    for col in COMPLICATIONS:
        y = _binarize_target(targets, col)
        positive = int(y.sum())
        rate = positive / len(y) * 100
        print(f"  {col:12s}: {positive:4d} ({rate:5.1f}%)")
