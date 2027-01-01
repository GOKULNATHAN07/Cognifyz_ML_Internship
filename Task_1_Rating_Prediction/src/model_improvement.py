"""Training-only cross-validation and controlled Decision Tree improvement."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Mapping, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.feature_analysis import calculate_permutation_importance
from src.model_evaluation import calculate_regression_metrics
from src.model_training import (
    ARTIFACT_PATHS,
    RANDOM_STATE,
    load_modelling_dataset,
    split_dataset,
)
from src.preprocessing import make_decision_tree_preprocessor


TARGET_COLUMN = "Aggregate rating"
CANDIDATE_PATH = PROJECT_DIR / "models" / "decision_tree_tuned_candidate.joblib"
REPORT_PATH = PROJECT_DIR / "outputs" / "reports" / "model_improvement_report.txt"
GRAPH_DIR = PROJECT_DIR / "outputs" / "graphs"

PARAMETER_GRID = {
    "regressor__max_depth": [4, 8, 12, None],
    "regressor__min_samples_split": [2, 10],
    "regressor__min_samples_leaf": [1, 5],
    "regressor__max_features": [None, "sqrt"],
}


def make_tunable_decision_tree_pipeline(X: pd.DataFrame) -> Pipeline:
    """Create the same complete preprocessing-and-estimator structure."""
    return Pipeline(
        steps=[
            ("preprocessing", make_decision_tree_preprocessor(X)),
            (
                "regressor",
                DecisionTreeRegressor(random_state=RANDOM_STATE),
            ),
        ]
    )


def run_training_grid_search(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> GridSearchCV:
    """Run 5-fold training-only grid search and return its fitted object."""
    pipeline = make_tunable_decision_tree_pipeline(X_train)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAMETER_GRID,
        scoring="neg_root_mean_squared_error",
        cv=5,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def save_original_tuned_comparison(
    comparison: pd.DataFrame,
    path: Path,
) -> None:
    """Plot test RMSE and R2 for original and tuned decision trees."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    names = comparison["Model"].tolist()
    axes[0].bar(names, comparison["Test RMSE"])
    axes[0].set_ylabel("Test RMSE (lower is better)")
    axes[0].set_title("Decision Tree test RMSE")
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].bar(names, comparison["Test R2"], color="#70ad47")
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_ylabel("Test R-squared (higher is better)")
    axes[1].set_title("Decision Tree test R-squared")
    axes[1].tick_params(axis="x", rotation=15)
    fig.suptitle("Original versus tuned Decision Tree")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_overall_model_comparison(
    comparison: pd.DataFrame,
    path: Path,
) -> None:
    """Plot Stage 8 test RMSE and R2 for all final comparison models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    names = comparison["Model"].tolist()
    axes[0].bar(names, comparison["Test RMSE"], color="#4472c4")
    axes[0].set_ylabel("Test RMSE")
    axes[0].set_title("All models: test RMSE")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(names, comparison["Test R2"], color="#70ad47")
    axes[1].axhline(0, color="black", linewidth=1)
    axes[1].set_ylabel("Test R-squared")
    axes[1].set_title("All models: test R-squared")
    axes[1].tick_params(axis="x", rotation=20)
    fig.suptitle("Stage 8 overall test-set comparison")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_improvement_report(
    search: GridSearchCV,
    original_metrics: Mapping[str, float],
    tuned_metrics: Mapping[str, float],
    linear_metrics: Mapping[str, float],
    dummy_metrics: Mapping[str, float],
    original_train_metrics: Mapping[str, float],
    tuned_train_metrics: Mapping[str, float],
    cv_table: pd.DataFrame,
) -> str:
    """Create an evidence-based text report for controlled tuning."""
    best_params = {
        name.replace("regressor__", ""): value
        for name, value in search.best_params_.items()
    }
    best_cv_rmse = float(-search.best_score_)
    original_gap = (
        original_metrics["RMSE"] - original_train_metrics["RMSE"]
    )
    tuned_gap = tuned_metrics["RMSE"] - tuned_train_metrics["RMSE"]
    tuned_vs_original = tuned_metrics["RMSE"] - original_metrics["RMSE"]

    if tuned_gap < original_gap:
        gap_assessment = (
            f"The RMSE train/test gap decreased from {original_gap:.6f} "
            f"to {tuned_gap:.6f}, consistent with reduced overfitting."
        )
    elif tuned_gap > original_gap:
        gap_assessment = (
            f"The RMSE train/test gap increased from {original_gap:.6f} "
            f"to {tuned_gap:.6f}; this does not demonstrate reduced overfitting."
        )
    else:
        gap_assessment = (
            f"The RMSE train/test gap was unchanged at {tuned_gap:.6f}; "
            "the tuning result does not demonstrate reduced overfitting."
        )

    if tuned_metrics["RMSE"] < original_metrics["RMSE"]:
        heldout_assessment = (
            f"Tuned test RMSE improved by "
            f"{-tuned_vs_original:.6f} rating points versus the original "
            "Decision Tree."
        )
    elif tuned_metrics["RMSE"] > original_metrics["RMSE"]:
        heldout_assessment = (
            f"Tuned test RMSE worsened by "
            f"{tuned_vs_original:.6f} rating points versus the original "
            "Decision Tree."
        )
    else:
        heldout_assessment = (
            "Tuned and original Decision Tree test RMSE were unchanged."
        )

    comparison_lines = []
    for name, metrics in (
        ("Original Decision Tree", original_metrics),
        ("Tuned Decision Tree", tuned_metrics),
        ("Linear Regression", linear_metrics),
        ("Dummy Mean", dummy_metrics),
    ):
        comparison_lines.append(
            f"| {name} | {metrics['MSE']:.6f} | {metrics['RMSE']:.6f} | "
            f"{metrics['MAE']:.6f} | {metrics['R2']:.6f} |"
        )

    lines = [
        "CONTROLLED DECISION TREE MODEL IMPROVEMENT REPORT",
        "=" * 92,
        "Search methodology:",
        "- Existing 80:20 split; random_state=42.",
        "- Training rows only: 5,922.",
        "- Held-out test rows: 1,481.",
        "- Complete preprocessing-and-estimator pipeline.",
        "- 5-fold cross-validation.",
        "- Scoring: neg_root_mean_squared_error.",
        "- Preprocessing fitted independently within each training fold.",
        "- Test set used only once after hyperparameter selection.",
        "",
        "Parameter grid:",
        "  - max_depth: [4, 8, 12, None]",
        "  - min_samples_split: [2, 10]",
        "  - min_samples_leaf: [1, 5]",
        "  - max_features: [None, 'sqrt']",
        f"Combinations evaluated: {len(cv_table)}.",
        "",
        "Selected parameters:",
        *[
            f"- {name}: {value!r}"
            for name, value in sorted(best_params.items())
        ],
        f"Best cross-validation RMSE: {best_cv_rmse:.6f}.",
        "",
        "Cross-validation summary:",
        cv_table[
            [
                "rank_test_rmse",
                "max_depth",
                "min_samples_split",
                "min_samples_leaf",
                "max_features",
                "mean_test_rmse",
                "std_test_rmse",
                "mean_train_rmse",
            ]
        ].head(20).to_string(index=False),
        "",
        "Train/test comparison:",
        f"| Model | Train RMSE | Train R2 | Test RMSE | Test R2 |",
        "| --- | ---: | ---: | ---: | ---: |",
        (
            f"| Original Decision Tree | {original_train_metrics['RMSE']:.6f} | "
            f"{original_train_metrics['R2']:.6f} | "
            f"{original_metrics['RMSE']:.6f} | {original_metrics['R2']:.6f} |"
        ),
        (
            f"| Tuned Decision Tree | {tuned_train_metrics['RMSE']:.6f} | "
            f"{tuned_train_metrics['R2']:.6f} | "
            f"{tuned_metrics['RMSE']:.6f} | {tuned_metrics['R2']:.6f} |"
        ),
        "",
        "Final test metric comparison:",
        "| Model | MSE | RMSE | MAE | R2 |",
        "| --- | ---: | ---: | ---: | ---: |",
        *comparison_lines,
        "",
        "Overfitting assessment:",
        gap_assessment,
        heldout_assessment,
        "",
        "Practical comparison:",
        (
            f"Tuned Decision Tree test RMSE={tuned_metrics['RMSE']:.6f}; "
            f"Linear Regression test RMSE={linear_metrics['RMSE']:.6f}; "
            f"Dummy Mean test RMSE={dummy_metrics['RMSE']:.6f}."
        ),
        (
            "The tuned model has a practical advantage over Linear Regression "
            "on this held-out split."
            if tuned_metrics["RMSE"] < linear_metrics["RMSE"]
            else "The tuned model does not have a lower test RMSE than Linear "
            "Regression on this held-out split."
        ),
        "No claim beyond the actual held-out measurements is made.",
        "No further tuning or test-set-driven feature selection was performed.",
        "",
    ]
    return "\n".join(lines) + "\n"


def run_stage8(
    overwrite: bool = False,
) -> dict[str, object]:
    """Execute feature analysis and training-only controlled improvement."""
    dataset_path = PROJECT_DIR / "data" / "processed" / "modelling_dataset.csv"
    frame = load_modelling_dataset(dataset_path)
    X_train, X_test, y_train, y_test = split_dataset(frame)

    from src.feature_analysis import (
        build_feature_importance_report,
        get_decision_tree_importance,
        get_linear_coefficients,
        save_decision_tree_importance,
        save_linear_coefficients,
        save_permutation_importance,
    )
    from src.model_evaluation import calculate_regression_metrics

    feature_report_path = (
        PROJECT_DIR / "outputs" / "reports" / "feature_importance_report.txt"
    )
    stage_graph_paths = [
        GRAPH_DIR / "decision_tree_feature_importance_stage8.png",
        GRAPH_DIR / "linear_regression_coefficients_stage8.png",
        GRAPH_DIR / "permutation_importance_stage8.png",
        GRAPH_DIR / "decision_tree_original_vs_tuned_stage8.png",
        GRAPH_DIR / "overall_model_comparison_stage8.png",
    ]
    stage_outputs = [
        feature_report_path,
        REPORT_PATH,
        CANDIDATE_PATH,
        *stage_graph_paths,
    ]
    if not overwrite:
        existing = [path for path in stage_outputs if path.exists()]
        if existing:
            raise FileExistsError(
                "Refusing to overwrite existing Stage 8 output(s): "
                + ", ".join(str(path) for path in existing)
            )

    linear_pipeline = joblib.load(
        PROJECT_DIR / "models" / "linear_regression_pipeline.joblib"
    )
    decision_pipeline = joblib.load(
        PROJECT_DIR / "models" / "decision_tree_pipeline.joblib"
    )
    dummy_pipeline = joblib.load(
        PROJECT_DIR / "models" / "dummy_mean_pipeline.joblib"
    )

    decision_detail, decision_aggregated = get_decision_tree_importance(
        decision_pipeline
    )
    linear_detail, linear_aggregated = get_linear_coefficients(linear_pipeline)

    permutation = calculate_permutation_importance(
        {
            "Linear Regression": linear_pipeline,
            "Decision Tree": decision_pipeline,
        },
        X_test,
        y_test,
        random_state=RANDOM_STATE,
        n_repeats=10,
    )

    importance_report = build_feature_importance_report(
        decision_detail,
        decision_aggregated,
        linear_detail,
        linear_aggregated,
        permutation,
        float(linear_pipeline.named_steps["regressor"].intercept_),
    )

    search = run_training_grid_search(X_train, y_train)
    cv_table = pd.DataFrame(search.cv_results_)
    rank_test_columns = [
        column
        for column in cv_table.columns
        if column.startswith("rank_test")
    ]
    mean_test_columns = [
        column
        for column in cv_table.columns
        if column.startswith("mean_test")
    ]
    std_test_columns = [
        column
        for column in cv_table.columns
        if column.startswith("std_test")
    ]
    mean_train_columns = [
        column
        for column in cv_table.columns
        if column.startswith("mean_train")
    ]
    if not rank_test_columns or not mean_test_columns:
        raise RuntimeError(
            "GridSearchCV did not expose the expected test ranking or score columns."
        )
    rank_test_column = rank_test_columns[0]
    mean_test_column = mean_test_columns[0]
    mean_train_column = mean_train_columns[0] if mean_train_columns else None
    cv_table["rank_test_rmse"] = cv_table[rank_test_column]
    cv_table["mean_test_rmse"] = -cv_table[mean_test_column]
    cv_table["std_test_rmse"] = (
        cv_table[std_test_columns[0]]
        if std_test_columns
        else np.nan
    )
    cv_table["mean_train_rmse"] = (
        -cv_table[mean_train_column]
        if mean_train_column is not None
        else np.nan
    )
    cv_table["max_depth"] = cv_table["param_regressor__max_depth"].map(
        lambda value: str(value)
    )
    cv_table["min_samples_split"] = cv_table[
        "param_regressor__min_samples_split"
    ].map(int)
    cv_table["min_samples_leaf"] = cv_table[
        "param_regressor__min_samples_leaf"
    ].map(int)
    cv_table["max_features"] = cv_table["param_regressor__max_features"].map(
        lambda value: "None" if value is None else str(value)
    )
    cv_table = cv_table.sort_values("rank_test_rmse")

    tuned_pipeline = search.best_estimator_
    tuned_train_prediction = tuned_pipeline.predict(X_train)
    tuned_test_prediction = tuned_pipeline.predict(X_test)
    tuned_train_metrics = calculate_regression_metrics(
        y_train, tuned_train_prediction
    )
    tuned_test_metrics = calculate_regression_metrics(
        y_test, tuned_test_prediction
    )

    original_train_prediction = decision_pipeline.predict(X_train)
    original_test_prediction = decision_pipeline.predict(X_test)
    original_train_metrics = calculate_regression_metrics(
        y_train, original_train_prediction
    )
    original_test_metrics = calculate_regression_metrics(
        y_test, original_test_prediction
    )
    linear_test_metrics = calculate_regression_metrics(
        y_test, linear_pipeline.predict(X_test)
    )
    dummy_test_metrics = calculate_regression_metrics(
        y_test, dummy_pipeline.predict(X_test)
    )

    comparison = pd.DataFrame(
        [
            {
                "Model": "Original Decision Tree",
                "Train RMSE": original_train_metrics["RMSE"],
                "Train R2": original_train_metrics["R2"],
                **{
                    f"Test {name}": original_test_metrics[name]
                    for name in ("MSE", "RMSE", "MAE", "R2")
                },
            },
            {
                "Model": "Tuned Decision Tree",
                "Train RMSE": tuned_train_metrics["RMSE"],
                "Train R2": tuned_train_metrics["R2"],
                **{
                    f"Test {name}": tuned_test_metrics[name]
                    for name in ("MSE", "RMSE", "MAE", "R2")
                },
            },
            {
                "Model": "Linear Regression",
                "Train RMSE": np.nan,
                "Train R2": np.nan,
                **{
                    f"Test {name}": linear_test_metrics[name]
                    for name in ("MSE", "RMSE", "MAE", "R2")
                },
            },
            {
                "Model": "Dummy Mean",
                "Train RMSE": np.nan,
                "Train R2": np.nan,
                **{
                    f"Test {name}": dummy_test_metrics[name]
                    for name in ("MSE", "RMSE", "MAE", "R2")
                },
            },
        ]
    )

    improvement_report = build_improvement_report(
        search,
        original_test_metrics,
        tuned_test_metrics,
        linear_test_metrics,
        dummy_test_metrics,
        original_train_metrics,
        tuned_train_metrics,
        cv_table,
    )

    feature_report_path.parent.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATE_PATH.parent.mkdir(parents=True, exist_ok=True)

    save_decision_tree_importance(
        decision_aggregated, stage_graph_paths[0]
    )
    save_linear_coefficients(linear_detail, stage_graph_paths[1])
    save_permutation_importance(permutation, stage_graph_paths[2])
    save_original_tuned_comparison(
        comparison.iloc[:2], stage_graph_paths[3]
    )
    save_overall_model_comparison(comparison, stage_graph_paths[4])

    feature_report_path.write_text(importance_report, encoding="utf-8")
    REPORT_PATH.write_text(improvement_report, encoding="utf-8")
    joblib.dump(tuned_pipeline, CANDIDATE_PATH)

    reloaded = joblib.load(CANDIDATE_PATH)
    reloaded_test_prediction = reloaded.predict(X_test)
    if not np.allclose(
        reloaded_test_prediction,
        tuned_test_prediction,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise RuntimeError(
            "Reloaded tuned candidate predictions differ from in-memory predictions."
        )

    for path in stage_outputs:
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"Stage 8 output missing or empty: {path}")

    return {
        "search": search,
        "cv_table": cv_table,
        "comparison": comparison,
        "tuned_metrics": tuned_test_metrics,
        "original_metrics": original_test_metrics,
        "permutation": permutation,
        "decision_aggregated": decision_aggregated,
        "linear_detail": linear_detail,
        "linear_aggregated": linear_aggregated,
        "output_paths": tuple(stage_outputs),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace Stage 8 outputs if they already exist.",
    )
    args = parser.parse_args(argv)
    try:
        result = run_stage8(overwrite=args.overwrite)
        print(
            f"Combinations evaluated: {len(result['cv_table'])}"
        )
        print(
            f"Best parameters: "
            f"{result['search'].best_params_}"
        )
        print(
            f"Best cross-validation RMSE: "
            f"{-result['search'].best_score_:.6f}"
        )
        print("Test metrics:")
        for name, metrics in (
            ("Original Decision Tree", result["original_metrics"]),
            ("Tuned Decision Tree", result["tuned_metrics"]),
        ):
            print(
                f"{name}: MSE={metrics['MSE']:.6f}, "
                f"RMSE={metrics['RMSE']:.6f}, MAE={metrics['MAE']:.6f}, "
                f"R2={metrics['R2']:.6f}"
            )
        for path in result["output_paths"]:
            print(f"Verified output: {path}")
    except (FileExistsError, OSError, RuntimeError, ValueError, TypeError) as error:
        parser.exit(1, f"Stage 8 failed: {error}\n")


if __name__ == "__main__":
    main()
