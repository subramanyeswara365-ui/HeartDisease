"""Model training and evaluation for MI complication prediction."""

from __future__ import annotations

import json
import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import COMPLICATIONS, CV_FOLDS, RANDOM_STATE, RESULTS_DIR, TIME_MOMENTS
from data import (
    build_preprocessing_pipeline,
    load_dataset,
    prepare_data,
    summarize_dataset,
)
from plots import (
    CONFUSION_DIR,
    CURVES_DIR,
    MODELS_DIR,
    plot_confusion_matrix,
    plot_pr_curves,
    plot_roc_curves,
)

METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "roc_auc",
    "pr_auc",
    "balanced_accuracy",
    "mcc",
]

SCORERS = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
    "specificity": make_scorer(recall_score, pos_label=0, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "balanced_accuracy": "balanced_accuracy",
    "mcc": make_scorer(matthews_corrcoef),
}


def get_models() -> dict[str, Any]:
    """Return classifiers with settings suited to imbalanced medical data."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "SVM": CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE),
            cv=3,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            scale_pos_weight=1,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def _scale_pos_weight(y: pd.Series) -> float:
    negatives = (y == 0).sum()
    positives = (y == 1).sum()
    return negatives / positives if positives > 0 else 1.0


def _cv_folds(y: pd.Series) -> int:
    min_class = int(y.value_counts().min())
    return max(2, min(CV_FOLDS, min_class))


def _make_cv(y: pd.Series) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=_cv_folds(y),
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def cross_validate_model(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, float]:
    """Evaluate a model with stratified k-fold CV on the full dataset."""
    cv = _make_cv(y)
    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring=SCORERS,
        n_jobs=-1,
        error_score=np.nan,
    )

    metrics: dict[str, float] = {}
    for metric in METRIC_COLUMNS:
        values = scores[f"test_{metric}"]
        metrics[f"{metric}_mean"] = float(np.nanmean(values))
        metrics[f"{metric}_std"] = float(np.nanstd(values))
    metrics["cv_folds"] = cv.get_n_splits()
    return metrics


def out_of_fold_predictions(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cross-validated predictions and probabilities."""
    cv = _make_cv(y)
    y_pred = cross_val_predict(pipeline, X, y, cv=cv, method="predict", n_jobs=-1)
    y_proba = cross_val_predict(
        pipeline, X, y, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    return y_pred, y_proba


def evaluate_predictions(
    y: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    """Compute metrics from predictions."""
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y, y_pred, pos_label=1, zero_division=0),
        "specificity": recall_score(y, y_pred, pos_label=0, zero_division=0),
        "f1": f1_score(y, y_pred, pos_label=1, zero_division=0),
        "roc_auc": roc_auc_score(y, y_proba) if y.nunique() > 1 else float("nan"),
        "pr_auc": average_precision_score(y, y_proba) if y.nunique() > 1 else float("nan"),
        "balanced_accuracy": balanced_accuracy_score(y, y_pred),
        "mcc": matthews_corrcoef(y, y_pred),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


def save_best_model(
    pipeline,
    time_moment: str,
    complication: str,
    model_name: str,
    feature_names: list[str],
    metrics: dict[str, Any],
) -> str:
    """Fit pipeline on full data and persist to results/models/."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    filename = f"{time_moment}_{complication}_best.joblib"
    path = os.path.join(MODELS_DIR, filename)

    artifact = {
        "pipeline": pipeline,
        "time_moment": time_moment,
        "complication": complication,
        "model_name": model_name,
        "feature_names": feature_names,
        "metrics": metrics,
    }
    joblib.dump(artifact, path)

    meta_path = os.path.join(MODELS_DIR, f"{time_moment}_{complication}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "time_moment": time_moment,
                "complication": complication,
                "model_name": model_name,
                "feature_names": feature_names,
                "metrics": {k: v for k, v in metrics.items() if k != "pipeline"},
            },
            f,
            indent=2,
        )
    return path


def save_visualizations(
    y: pd.Series,
    oof_predictions: dict[str, np.ndarray],
    oof_probabilities: dict[str, np.ndarray],
    best_model_name: str,
    time_moment: str,
    complication: str,
) -> dict[str, str]:
    """Save ROC, PR curves and best-model confusion matrix."""
    y_array = y.to_numpy()
    paths = {
        "roc": plot_roc_curves(y_array, oof_probabilities, time_moment, complication),
        "pr": plot_pr_curves(y_array, oof_probabilities, time_moment, complication),
        "confusion_matrix": plot_confusion_matrix(
            y_array,
            oof_predictions[best_model_name],
            time_moment,
            complication,
            best_model_name,
        ),
    }
    return paths


def train_and_evaluate(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    time_moment: str,
    complication: str,
) -> list[dict[str, Any]]:
    """Train all models for one complication at one time moment."""
    X, y = prepare_data(features, targets, complication, time_moment)

    if y.nunique() < 2:
        print(f"  Skipping {complication}: only one class present.")
        return []

    results = []
    oof_predictions: dict[str, np.ndarray] = {}
    oof_probabilities: dict[str, np.ndarray] = {}
    fitted_pipelines: dict[str, Any] = {}

    for name, model in get_models().items():
        if name == "XGBoost":
            model.set_params(scale_pos_weight=_scale_pos_weight(y))

        pipeline = build_preprocessing_pipeline(model)
        cv_metrics = cross_validate_model(pipeline, X, y)
        y_pred, y_proba = out_of_fold_predictions(pipeline, X, y)
        oof_predictions[name] = y_pred
        oof_probabilities[name] = y_proba

        pipeline.fit(X, y)
        fitted_pipelines[name] = pipeline
        oof_metrics = evaluate_predictions(y, y_pred, y_proba)

        row: dict[str, Any] = {
            "time_moment": time_moment,
            "complication": complication,
            "model": name,
            "n_samples": len(X),
            "n_features": X.shape[1],
            "positive_rate": float(y.mean()),
            "cv_folds": cv_metrics["cv_folds"],
        }
        for metric in METRIC_COLUMNS:
            row[f"cv_{metric}_mean"] = cv_metrics[f"{metric}_mean"]
            row[f"cv_{metric}_std"] = cv_metrics[f"{metric}_std"]
            row[f"oof_{metric}"] = oof_metrics[metric]

        row.update(
            {
                "true_positives": oof_metrics["true_positives"],
                "true_negatives": oof_metrics["true_negatives"],
                "false_positives": oof_metrics["false_positives"],
                "false_negatives": oof_metrics["false_negatives"],
            }
        )
        results.append(row)

    best = max(results, key=lambda r: r["cv_f1_mean"])
    save_visualizations(
        y,
        oof_predictions,
        oof_probabilities,
        best["model"],
        time_moment,
        complication,
    )
    save_best_model(
        fitted_pipelines[best["model"]],
        time_moment,
        complication,
        best["model"],
        list(X.columns),
        best,
    )

    return results


def print_metrics_table(
    results: list[dict[str, Any]],
    time_moment: str,
    complication: str,
) -> None:
    """Print a formatted metrics table for one complication/time moment."""
    if not results:
        return

    n_samples = results[0]["n_samples"]
    n_features = results[0]["n_features"]
    cv_folds = results[0]["cv_folds"]
    best = max(results, key=lambda r: r["cv_f1_mean"])

    print(f"\n  Complication: {complication}  |  Samples: {n_samples}  |  Features: {n_features}")
    print(f"  {'Model':<22} {'Precision':>10} {'Recall':>10} {'F1':>10} {'ROC-AUC':>10} {'PR-AUC':>10} {'Spec.':>10} {'Bal.Acc':>10} {'MCC':>10}")
    print(f"  {'-' * 22} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10} {'-' * 10}")
    for row in results:
        marker = " *" if row["model"] == best["model"] else ""
        print(
            f"  {row['model']:<22} "
            f"{row['cv_precision_mean']:>10.3f} "
            f"{row['cv_recall_mean']:>10.3f} "
            f"{row['cv_f1_mean']:>10.3f} "
            f"{row['cv_roc_auc_mean']:>10.3f} "
            f"{row['cv_pr_auc_mean']:>10.3f} "
            f"{row['cv_specificity_mean']:>10.3f} "
            f"{row['cv_balanced_accuracy_mean']:>10.3f} "
            f"{row['cv_mcc_mean']:>10.3f}"
            f"{marker}"
        )
    print(f"  (Cross-validated mean over {cv_folds}-fold stratified CV; * = best model, plots saved)")


def print_best_models(results_df: pd.DataFrame) -> None:
    """Print top model per complication/time moment by CV F1."""
    if results_df.empty:
        return

    print("\n" + "=" * 90)
    print("BEST MODEL PER COMPLICATION AND TIME MOMENT (by CV F1-Score)")
    print("=" * 90)
    print(
        f"  {'Time':<10} {'Complication':<12} {'Model':<22} "
        f"{'Precision':>10} {'Recall':>10} {'F1':>8} {'ROC-AUC':>10} {'PR-AUC':>10}"
    )
    print(f"  {'-' * 10} {'-' * 12} {'-' * 22} {'-' * 10} {'-' * 10} {'-' * 8} {'-' * 10} {'-' * 10}")

    grouped = results_df.loc[
        results_df.groupby(["time_moment", "complication"])["cv_f1_mean"].idxmax()
    ]
    for _, row in grouped.iterrows():
        print(
            f"  {row['time_moment']:<10} {row['complication']:<12} {row['model']:<22} "
            f"{row['cv_precision_mean']:>10.3f} {row['cv_recall_mean']:>10.3f} "
            f"{row['cv_f1_mean']:>8.3f} {row['cv_roc_auc_mean']:>10.3f} "
            f"{row['cv_pr_auc_mean']:>10.3f}"
        )


def run_full_evaluation(
    complications: list[str] | None = None,
    time_moments: list[str] | None = None,
) -> pd.DataFrame:
    """Train and evaluate all models on the full dataset."""
    complications = complications or COMPLICATIONS
    time_moments = time_moments or TIME_MOMENTS

    features, targets = load_dataset()
    summarize_dataset(features, targets)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CURVES_DIR, exist_ok=True)
    os.makedirs(CONFUSION_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("\n" + "=" * 90)
    print("MODEL ASSESSMENT METRICS")
    print("Metrics: Precision, Recall, F1-Score, ROC-AUC, PR-AUC, Specificity,")
    print("         Balanced Accuracy, MCC  (reported as cross-validated means)")
    print("=" * 90)

    all_results: list[dict[str, Any]] = []
    for time_moment in time_moments:
        print(f"\n{'=' * 90}")
        print(f"TIME MOMENT: {time_moment.upper()}")
        print("=" * 90)
        for complication in complications:
            batch = train_and_evaluate(features, targets, time_moment, complication)
            print_metrics_table(batch, time_moment, complication)
            all_results.extend(batch)

    results_df = pd.DataFrame(all_results)
    results_path = os.path.join(RESULTS_DIR, "model_comparison.csv")
    results_df.to_csv(results_path, index=False)

    print_best_models(results_df)
    print(f"\nFull results saved to {results_path}")
    print(f"ROC & PR curves saved to {CURVES_DIR}/")
    print(f"Confusion matrices saved to {CONFUSION_DIR}/")
    print(f"Best models saved to {MODELS_DIR}/")
    return results_df
