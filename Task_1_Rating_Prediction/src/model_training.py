"""Train baseline and regression pipelines on one leakage-safe data split."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.data_cleaning import TARGET_COLUMN
from src.model_evaluation import (
    GRAPH_NAMES,
    REPORT_PATH,
    build_evaluation_report,
    evaluate_predictions,
    save_evaluation_outputs,
)
from src.preprocessing import (
    FORBIDDEN_INPUT_COLUMNS,
    make_decision_tree_preprocessor,
    make_linear_regression_preprocessor,
)


DEFAULT_DATASET = PROJECT_DIR / "data" / "processed" / "modelling_dataset.csv"
MODEL_DIR = PROJECT_DIR / "models"
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_NAMES = ("Linear Regression", "Decision Tree", "Dummy Mean")
ARTIFACT_PATHS = {
    "Linear Regression": MODEL_DIR / "linear_regression_pipeline.joblib",
    "Decision Tree": MODEL_DIR / "decision_tree_pipeline.joblib",
    "Dummy Mean": MODEL_DIR / "dummy_mean_pipeline.joblib",
}


@dataclass(frozen=True)
class TrainingResult:
    """Data and fitted artifacts produced by a single reproducible split."""

    dataset_path: Path
    dataset_shape: tuple[int, int]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    pipelines: Mapping[str, Pipeline]
    train_predictions: Mapping[str, np.ndarray]
    test_predictions: Mapping[str, np.ndarray]
    metrics: Mapping[str, Mapping[str, Mapping[str, float]]]
    output_paths: tuple[Path, ...]


def load_modelling_dataset(path: Path = DEFAULT_DATASET) -> pd.DataFrame:
    """Load and validate the approved modelling dataset."""
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig", encoding_errors="strict")
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise RuntimeError(f"Unable to load modelling dataset {path}: {error}") from error
    if frame.empty:
        raise ValueError(f"Modelling dataset is empty: {path}")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Modelling dataset does not contain target {TARGET_COLUMN!r}.")
    forbidden = sorted(
        (FORBIDDEN_INPUT_COLUMNS - {TARGET_COLUMN}).intersection(frame.columns)
    )
    if forbidden:
        raise ValueError(
            f"Modelling dataset contains approved-excluded columns: {forbidden}"
        )
    if frame[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target {TARGET_COLUMN!r} contains missing values.")
    if not pd.api.types.is_numeric_dtype(frame[TARGET_COLUMN]):
        raise TypeError(f"Target {TARGET_COLUMN!r} must be numeric.")
    if not frame[TARGET_COLUMN].gt(0).all():
        raise ValueError(
            "Modelling dataset must contain only positive-rated records."
        )
    return frame


def split_dataset(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split predictors and target once; callers reuse these exact partitions."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Dataset does not contain target {TARGET_COLUMN!r}.")
    y = frame[TARGET_COLUMN].copy()
    X = frame.drop(columns=[TARGET_COLUMN]).copy()
    forbidden = sorted(FORBIDDEN_INPUT_COLUMNS.intersection(X.columns))
    if forbidden:
        raise ValueError(f"Leakage or excluded columns found in predictors: {forbidden}")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    if not X_train.index.equals(y_train.index) or not X_test.index.equals(y_test.index):
        raise RuntimeError("Predictor and target split indices do not match.")
    if set(X_train.index).intersection(X_test.index):
        raise RuntimeError("Training and test indices overlap.")
    return X_train, X_test, y_train, y_test


def build_model_pipelines(X: pd.DataFrame) -> dict[str, Pipeline]:
    """Build raw-feature pipelines that fit preprocessing only during training."""
    return {
        "Linear Regression": Pipeline(
            steps=[
                ("preprocessing", make_linear_regression_preprocessor(X)),
                ("regressor", LinearRegression()),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessing", make_decision_tree_preprocessor(X)),
                ("regressor", DecisionTreeRegressor(random_state=RANDOM_STATE)),
            ]
        ),
        "Dummy Mean": Pipeline(
            steps=[
                ("preprocessing", make_linear_regression_preprocessor(X)),
                ("regressor", DummyRegressor(strategy="mean")),
            ]
        ),
    }


def fit_models(
    pipelines: Mapping[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fit each pipeline on training rows and predict train and held-out rows."""
    expected_names = set(MODEL_NAMES)
    if set(pipelines) != expected_names:
        raise ValueError(
            f"Expected pipelines {sorted(expected_names)}, got {sorted(pipelines)}."
        )
    train_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    for model_name in MODEL_NAMES:
        pipeline = pipelines[model_name]
        pipeline.fit(X_train, y_train)
        train_predictions[model_name] = np.asarray(
            pipeline.predict(X_train), dtype=float
        )
        test_predictions[model_name] = np.asarray(
            pipeline.predict(X_test), dtype=float
        )
    if not np.allclose(
        test_predictions["Dummy Mean"],
        float(y_train.mean()),
        rtol=1e-12,
        atol=1e-12,
    ):
        raise RuntimeError("Dummy Mean predictions do not match the training mean.")
    return train_predictions, test_predictions


def model_parameters(pipelines: Mapping[str, Pipeline]) -> dict[str, dict[str, object]]:
    """Return each final estimator's actual configured parameters."""
    return {
        name: dict(pipeline.named_steps["regressor"].get_params(deep=False))
        for name, pipeline in pipelines.items()
    }


def _format_parameters(parameters: Mapping[str, object]) -> str:
    return ", ".join(
        f"{name}={value!r}" for name, value in sorted(parameters.items())
    )


def run_training(
    dataset_path: Path = DEFAULT_DATASET,
    overwrite: bool = False,
) -> TrainingResult:
    """Train, evaluate, persist, reload, and report the three fixed pipelines."""
    dataset_path = dataset_path.resolve()
    frame = load_modelling_dataset(dataset_path)
    X_train, X_test, y_train, y_test = split_dataset(frame)
    pipelines = build_model_pipelines(X_train)
    train_shapes = (X_train.shape[0], X_train.shape[1])
    test_shapes = (X_test.shape[0], X_test.shape[1])
    print(f"Training shapes: X={X_train.shape}, y={y_train.shape}")
    print(f"Testing shapes: X={X_test.shape}, y={y_test.shape}")

    output_paths = [
        *ARTIFACT_PATHS.values(),
        REPORT_PATH,
        *(REPORT_PATH.parent.parent / "graphs" / name for name in GRAPH_NAMES),
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing model output(s): "
            + ", ".join(str(path) for path in existing)
        )

    train_predictions, test_predictions = fit_models(
        pipelines, X_train, y_train, X_test, y_test
    )
    metrics = evaluate_predictions(
        y_train,
        train_predictions,
        y_test,
        test_predictions,
    )
    parameters = model_parameters(pipelines)
    report = build_evaluation_report(
        dataset_path=dataset_path,
        dataset_shape=frame.shape,
        feature_names=list(X_train.columns),
        train_shape=train_shapes,
        test_shape=test_shapes,
        y_train=y_train,
        y_test=y_test,
        metrics=metrics,
        random_state=RANDOM_STATE,
        test_size=TEST_SIZE,
        parameters=parameters,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        for model_name, path in ARTIFACT_PATHS.items():
            joblib.dump(pipelines[model_name], path)
        evaluation_paths = save_evaluation_outputs(
            y_test,
            test_predictions,
            metrics,
            report,
            overwrite=overwrite,
        )
    except (OSError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"Failed to persist model evaluation outputs: {error}") from error

    for model_name, path in ARTIFACT_PATHS.items():
        try:
            reloaded_pipeline = joblib.load(path)
            reloaded_predictions = np.asarray(reloaded_pipeline.predict(X_test), dtype=float)
        except (OSError, ValueError, EOFError, ImportError) as error:
            raise RuntimeError(f"Unable to reload model artifact {path}: {error}") from error
        if not np.allclose(
            test_predictions[model_name],
            reloaded_predictions,
            rtol=1e-12,
            atol=1e-12,
        ):
            raise RuntimeError(
                f"Reloaded artifact predictions differ for {model_name}."
            )

    print("\nTest metrics:")
    for model_name, values in metrics.items():
        print(
            f"{model_name}: MSE={values['test']['MSE']:.6f}, "
            f"RMSE={values['test']['RMSE']:.6f}, "
            f"MAE={values['test']['MAE']:.6f}, "
            f"R2={values['test']['R2']:.6f}"
        )
    for path in output_paths:
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"Expected non-empty output was not created: {path}")
        print(f"Verified output: {path}")

    return TrainingResult(
        dataset_path=dataset_path,
        dataset_shape=frame.shape,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        pipelines=pipelines,
        train_predictions=train_predictions,
        test_predictions=test_predictions,
        metrics=metrics,
        output_paths=tuple(output_paths),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Preprocessed modelling CSV path.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace this stage's model artifacts, report, and graphs.",
    )
    args = parser.parse_args(argv)
    dataset_path = (
        args.dataset if args.dataset.is_absolute() else PROJECT_DIR / args.dataset
    )
    try:
        run_training(dataset_path, overwrite=args.overwrite)
    except (FileExistsError, FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"Model training/evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
