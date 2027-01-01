"""Evaluation metrics, reports, and visualizations for Task 1 regressors."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_DIR = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_DIR / "outputs" / "reports" / "model_evaluation_report.txt"
GRAPH_DIR = PROJECT_DIR / "outputs" / "graphs"
GRAPH_NAMES = (
    "linear_regression_actual_vs_predicted.png",
    "decision_tree_actual_vs_predicted.png",
    "residual_distributions.png",
    "model_comparison.png",
)


def calculate_regression_metrics(
    actual: Sequence[float] | np.ndarray,
    predicted: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Return standard regression metrics for one actual/prediction pair."""
    y_true = np.asarray(actual, dtype=float).reshape(-1)
    y_pred = np.asarray(predicted, dtype=float).reshape(-1)
    if y_true.size == 0:
        raise ValueError("Cannot calculate regression metrics for empty data.")
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Actual and predicted shapes differ: {y_true.shape} vs {y_pred.shape}."
        )
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Actual and predicted values must all be finite.")

    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluate_predictions(
    y_train: pd.Series,
    train_predictions: Mapping[str, Sequence[float] | np.ndarray],
    y_test: pd.Series,
    test_predictions: Mapping[str, Sequence[float] | np.ndarray],
) -> dict[str, dict[str, dict[str, float]]]:
    """Calculate in-sample training and held-out testing metrics per model."""
    if set(train_predictions) != set(test_predictions):
        raise ValueError("Training and test predictions must cover identical models.")
    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for model_name in train_predictions:
        metrics[model_name] = {
            "train": calculate_regression_metrics(
                y_train, train_predictions[model_name]
            ),
            "test": calculate_regression_metrics(y_test, test_predictions[model_name]),
        }
    return metrics


def build_evaluation_report(
    dataset_path: Path,
    dataset_shape: tuple[int, int],
    feature_names: Sequence[str],
    train_shape: tuple[int, int],
    test_shape: tuple[int, int],
    y_train: pd.Series,
    y_test: pd.Series,
    metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    parameters: Mapping[str, Mapping[str, object]],
    random_state: int,
    test_size: float,
) -> str:
    """Format split details, metrics, comparisons, and limitations in a report."""
    model_names = list(metrics)
    testing = {name: metrics[name]["test"] for name in model_names}
    dummy_rmse = testing["Dummy Mean"]["RMSE"]
    comparison_lines = []
    for name in ("Linear Regression", "Decision Tree"):
        score = testing[name]
        rmse_change = dummy_rmse - score["RMSE"]
        relative = rmse_change / dummy_rmse * 100 if dummy_rmse else 0.0
        comparison_lines.append(
            f"{name} test RMSE improvement over Dummy Mean: {rmse_change:.6f} "
            f"rating points ({relative:.2f}%)."
        )

    train_test_notes = []
    for name in model_names:
        train_metrics = metrics[name]["train"]
        test_metrics = metrics[name]["test"]
        gap = test_metrics["RMSE"] - train_metrics["RMSE"]
        if name == "Dummy Mean":
            description = (
                "The DummyRegressor predicts only the mean rating learned from "
                "the training target."
            )
        elif gap > max(0.1, train_metrics["RMSE"] * 0.25):
            description = (
                f"Test RMSE exceeds training RMSE by {gap:.6f}; this is a "
                "generalization gap and may indicate overfitting."
            )
        elif test_metrics["R2"] < 0:
            description = (
                "Test R2 is negative: on this held-out split, the model performs "
                "worse than a constant predictor using the test-set mean."
            )
        else:
            description = (
                f"Train/test RMSE gap is {gap:.6f}; interpret alongside held-out "
                "metrics and the baseline rather than as proof of model quality."
            )
        train_test_notes.append(f"{name}: {description}")

    lines = [
        "MODEL TRAINING AND EVALUATION REPORT",
        "=" * 92,
        f"Dataset: {dataset_path.name}",
        f"Dataset shape: {dataset_shape[0]} rows x {dataset_shape[1]} columns "
        "(target included).",
        f"Target: Aggregate rating; training mean={y_train.mean():.6f}, "
        f"testing mean={y_test.mean():.6f}.",
        f"Train/test split: {1 - test_size:.0%}/{test_size:.0%}; "
        f"random_state={random_state}.",
        f"Training predictors: {train_shape[0]} rows x {train_shape[1]} columns.",
        f"Testing predictors: {test_shape[0]} rows x {test_shape[1]} columns.",
        "Both regressors and the dummy baseline use exactly the same split.",
        "Feature list: " + ", ".join(feature_names),
        "Target and approved leakage columns were excluded from X.",
        "Preprocessors were embedded in sklearn Pipelines and fit through "
        "Pipeline.fit(X_train, y_train) only; test data was passed to predict "
        "after fitting.",
        "",
        "ALGORITHMS AND HYPERPARAMETERS",
        "-" * 92,
        *[
            f"{name}: {', '.join(f'{key}={value!r}' for key, value in sorted(parameters[name].items()))}"
            for name in model_names
        ],
        "No hyperparameter search or model tuning was performed.",
        "",
        "METRICS (TRAINING IS IN-SAMPLE; TESTING IS HELD OUT)",
        "-" * 92,
        "| Model | Split | MSE | RMSE | MAE | R2 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name in model_names:
        for split in ("train", "test"):
            values = metrics[name][split]
            lines.append(
                f"| {name} | {split.title()} | {values['MSE']:.6f} | "
                f"{values['RMSE']:.6f} | {values['MAE']:.6f} | "
                f"{values['R2']:.6f} |"
            )
    lines.extend(
        [
            "",
            "BASELINE COMPARISON",
            "-" * 92,
            *comparison_lines,
            "Lower test MSE/RMSE/MAE and higher test R2 than the mean baseline "
            "indicate improvement on this split. These comparisons do not "
            "establish performance on other splits or future populations.",
            "",
            "OBSERVATIONS AND LIMITATIONS",
            "-" * 92,
            *train_test_notes,
            "Prediction errors are measured in rating points for RMSE and MAE; "
            "MSE is in squared rating points. R2 below zero means the model is "
            "worse than predicting the test-set mean for this test sample.",
            "The single random split is not cross-validation. Restaurant-, "
            "city-, or time-based generalization was not evaluated.",
            "The decision tree uses defaults and may overfit; no tuning was done.",
            "Votes and target-derived fields were excluded according to the "
            "approved feature policy. The remaining feature availability and "
            "dataset snapshot may not represent a prospective deployment setting.",
            "Feature importance analysis is deferred pending user approval.",
            "",
            "VISUALIZATIONS",
            "-" * 92,
            *(f"outputs/graphs/{name}" for name in GRAPH_NAMES),
            "",
            "No feature importance analysis or model improvement was performed.",
            "",
        ]
    )
    return "\n".join(lines)


def save_actual_vs_predicted(
    model_name: str,
    actual: Sequence[float] | np.ndarray,
    predicted: Sequence[float] | np.ndarray,
    path: Path,
) -> None:
    """Save an actual-vs-predicted scatter plot with an identity reference."""
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(predicted, dtype=float)
    low = float(min(y_true.min(), y_pred.min()))
    high = float(max(y_true.max(), y_pred.max()))
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(y_true, y_pred, alpha=0.45, s=22, edgecolors="none")
    axis.plot([low, high], [low, high], color="black", linestyle="--", label="Ideal")
    axis.set_xlabel("Actual Aggregate rating")
    axis.set_ylabel("Predicted Aggregate rating")
    axis.set_title(f"{model_name}: actual vs predicted")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_residual_distribution(
    actual: Sequence[float] | np.ndarray,
    predictions: Mapping[str, Sequence[float] | np.ndarray],
    path: Path,
) -> None:
    """Plot test residual distributions for both regressors and the baseline."""
    y_true = np.asarray(actual, dtype=float)
    fig, axis = plt.subplots(figsize=(9, 6))
    for name, predicted in predictions.items():
        residuals = y_true - np.asarray(predicted, dtype=float)
        axis.hist(residuals, bins=35, alpha=0.45, label=name)
    axis.axvline(0, color="black", linestyle="--", linewidth=1)
    axis.set_xlabel("Residual (actual - predicted), rating points")
    axis.set_ylabel("Record count")
    axis.set_title("Held-out residual distributions")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_model_comparison(
    metrics: Mapping[str, Mapping[str, Mapping[str, float]]], path: Path
) -> None:
    """Plot held-out error metrics and R2 without mixing their scales."""
    names = list(metrics)
    error_metrics = ("RMSE", "MAE")
    positions = np.arange(len(names))
    width = 0.36
    fig, (error_axis, r2_axis) = plt.subplots(1, 2, figsize=(12, 5))
    for offset, metric in enumerate(error_metrics):
        values = [metrics[name]["test"][metric] for name in names]
        error_axis.bar(
            positions + (offset - 0.5) * width,
            values,
            width,
            label=metric,
        )
    error_axis.set_xticks(positions, names, rotation=15, ha="right")
    error_axis.set_ylabel("Error (rating points)")
    error_axis.set_title("Held-out error (lower is better)")
    error_axis.legend()
    r2_values = [metrics[name]["test"]["R2"] for name in names]
    r2_axis.bar(names, r2_values, color=["#4472c4", "#ed7d31", "#70ad47"])
    r2_axis.axhline(0, color="black", linewidth=1)
    r2_axis.set_ylabel("R-squared")
    r2_axis.set_title("Held-out R2 (higher is better)")
    r2_axis.tick_params(axis="x", rotation=15)
    fig.suptitle("Test-set model comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_evaluation_outputs(
    y_test: pd.Series,
    predictions: Mapping[str, Sequence[float] | np.ndarray],
    metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
    report: str,
    overwrite: bool = False,
) -> list[Path]:
    """Write the evaluation report and four test-set visualization files."""
    output_paths = [REPORT_PATH, *(GRAPH_DIR / name for name in GRAPH_NAMES)]
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing evaluation output(s): "
            + ", ".join(str(path) for path in existing)
        )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    save_actual_vs_predicted(
        "Linear Regression",
        y_test,
        predictions["Linear Regression"],
        output_paths[1],
    )
    save_actual_vs_predicted(
        "Decision Tree",
        y_test,
        predictions["Decision Tree"],
        output_paths[2],
    )
    save_residual_distribution(y_test, predictions, output_paths[3])
    save_model_comparison(metrics, output_paths[4])
    REPORT_PATH.write_text(report, encoding="utf-8")
    return output_paths
