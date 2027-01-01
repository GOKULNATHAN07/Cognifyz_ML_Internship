"""Feature-level analysis for saved Task 1 regression pipelines."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

TARGET_COLUMN = "Aggregate rating"
GRAPH_DIR = PROJECT_DIR / "outputs" / "graphs"


def transformed_name_table(pipeline: Pipeline) -> tuple[list[str], list[str]]:
    """Return transformed names and original-name mappings."""
    preprocessing = pipeline.named_steps["preprocessing"]
    transformed_names = [
        str(name) for name in preprocessing.get_feature_names_out()
    ]
    original_names: list[str] = []
    for name in transformed_names:
        if name.startswith("numeric__"):
            original_names.append(name.split("__", 1)[1])
        elif name.startswith("categorical__"):
            original_names.append(name.split("__", 1)[1].split("_", 1)[0])
        elif name.startswith("cuisines__"):
            original_names.append("Cuisines")
        else:
            original_names.append(name.split("__", 1)[0])

    # ColumnTransformer names are unambiguous enough to recover the source
    # feature without relying on a one-off split of category values.
    # Refine known prefixes using the fitted transformer metadata.
    original_names = []
    feature_names = preprocessing.feature_names_in_.tolist()
    numeric_columns = list(
        preprocessing.transformers_[0][2]
    ) if preprocessing.transformers_ else []
    categorical_columns = []
    cuisine_columns = []
    for transformer_name, transformer, columns in preprocessing.transformers_:
        if transformer_name == "numeric":
            numeric_columns = list(columns)
        elif transformer_name == "categorical":
            categorical_columns = list(columns)
        elif transformer_name == "cuisines":
            cuisine_columns = list(columns)

    for name in transformed_names:
        if name.startswith("numeric__"):
            suffix = name.split("__", 1)[1]
            original_names.append(
                next((column for column in numeric_columns if suffix == column), suffix)
            )
        elif name.startswith("categorical__"):
            suffix = name.split("__", 1)[1]
            matched = False
            for column in categorical_columns:
                if suffix == column or suffix.startswith(f"{column}_"):
                    original_names.append(column)
                    matched = True
                    break
            if not matched:
                original_names.append("Categorical feature")
        elif name.startswith("cuisines__"):
            original_names.append(
                cuisine_columns[0] if cuisine_columns else "Cuisines"
            )
        else:
            original_names.append(
                next((column for column in feature_names if name.startswith(column)), name)
            )
    return transformed_names, original_names


def get_decision_tree_importance(
    pipeline: Pipeline,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract impurity importance and aggregate it by original predictor."""
    transformed_names, original_names = transformed_name_table(pipeline)
    estimator = pipeline.named_steps["regressor"]
    importance = np.asarray(estimator.feature_importances_, dtype=float)
    if len(transformed_names) != len(importance):
        raise RuntimeError(
            "Decision Tree importance and transformed feature name counts differ."
        )
    detail = pd.DataFrame(
        {
            "Transformed feature": transformed_names,
            "Original feature": original_names,
            "Importance": importance,
        }
    ).sort_values("Importance", ascending=False)
    aggregated = (
        detail.groupby("Original feature", as_index=False)["Importance"]
        .sum()
        .sort_values("Importance", ascending=False)
    )
    aggregated["Importance percentage"] = (
        aggregated["Importance"] / aggregated["Importance"].sum() * 100
    )
    return detail, aggregated


def get_linear_coefficients(
    pipeline: Pipeline,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract scaled linear coefficients and aggregate by original predictor."""
    transformed_names, original_names = transformed_name_table(pipeline)
    estimator = pipeline.named_steps["regressor"]
    coefficients = np.asarray(estimator.coef_, dtype=float).reshape(-1)
    if len(transformed_names) != len(coefficients):
        raise RuntimeError(
            "Linear Regression coefficient and transformed feature name counts differ."
        )
    detail = pd.DataFrame(
        {
            "Transformed feature": transformed_names,
            "Original feature": original_names,
            "Coefficient": coefficients,
            "Absolute coefficient": np.abs(coefficients),
        }
    )
    detail["Direction"] = np.where(
        detail["Coefficient"] >= 0, "Positive", "Negative"
    )
    detail = detail.sort_values("Absolute coefficient", ascending=False)

    aggregated = (
        detail.groupby("Original feature", as_index=False)
        .agg(
            Sum_of_coefficients=("Coefficient", "sum"),
            Mean_absolute_coefficient=("Absolute coefficient", "mean"),
            Largest_absolute_coefficient=("Absolute coefficient", "max"),
            Transformed_feature_count=("Coefficient", "count"),
        )
        .sort_values("Mean_absolute_coefficient", ascending=False)
    )
    return detail, aggregated


def calculate_permutation_importance(
    pipelines: Mapping[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    random_state: int = 42,
    n_repeats: int = 10,
) -> dict[str, pd.DataFrame]:
    """Permute original test columns for each complete saved pipeline."""
    results: dict[str, pd.DataFrame] = {}
    for model_name, pipeline in pipelines.items():
        importance = permutation_importance(
            pipeline,
            X_test,
            y_test,
            scoring="neg_root_mean_squared_error",
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1,
        )
        frame = pd.DataFrame(
            {
                "Original feature": X_test.columns,
                "Mean importance": importance.importances_mean,
                "Standard deviation": importance.importances_std,
            }
        ).sort_values("Mean importance", ascending=False)
        results[model_name] = frame
    return results


def save_decision_tree_importance(
    aggregated: pd.DataFrame,
    path: Path,
    top_n: int = 20,
) -> None:
    top = aggregated.head(top_n).sort_values("Importance")
    fig, axis = plt.subplots(figsize=(10, 8))
    axis.barh(top["Original feature"], top["Importance percentage"])
    axis.set_xlabel("Aggregated impurity importance (%)")
    axis.set_title("Decision Tree: impurity importance by original feature")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_linear_coefficients(
    detail: pd.DataFrame,
    path: Path,
    top_n: int = 20,
) -> None:
    top = detail.head(top_n).copy()
    top = top.sort_values("Coefficient")
    colors = np.where(top["Coefficient"] >= 0, "#4472c4", "#c0504d")
    fig, axis = plt.subplots(figsize=(11, 9))
    axis.barh(top["Transformed feature"], top["Coefficient"], color=colors)
    axis.axvline(0, color="black", linewidth=1)
    axis.set_xlabel("Coefficient in scaled Linear Regression feature space")
    axis.set_title("Largest absolute Linear Regression coefficients")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_permutation_importance(
    importance: Mapping[str, pd.DataFrame],
    path: Path,
    top_n: int = 15,
) -> None:
    combined_features = []
    for frame in importance.values():
        combined_features.extend(frame.head(top_n)["Original feature"].tolist())
    features = list(dict.fromkeys(combined_features))
    fig, axes = plt.subplots(
        len(importance), 1, figsize=(11, 4.5 * len(importance)), squeeze=False
    )
    for axis, (model_name, frame) in zip(axes.flat, importance.items()):
        frame = frame.set_index("Original feature").loc[
            [name for name in features if name in frame["Original feature"].values]
        ].reset_index()
        frame = frame.sort_values("Mean importance")
        axis.barh(
            frame["Original feature"],
            frame["Mean importance"],
            xerr=frame["Standard deviation"],
            alpha=0.85,
        )
        axis.axvline(0, color="black", linewidth=1)
        axis.set_xlabel("Decrease in neg-RMSE (positive is more important)")
        axis.set_title(f"{model_name}: test-set permutation importance")
    fig.suptitle("Original-column permutation importance (10 repeats)")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_feature_importance_report(
    decision_detail: pd.DataFrame,
    decision_aggregated: pd.DataFrame,
    linear_detail: pd.DataFrame,
    linear_aggregated: pd.DataFrame,
    permutation: Mapping[str, pd.DataFrame],
    linear_intercept: float,
) -> str:
    """Build an interpretation-focused feature-analysis report."""
    top_tree = decision_aggregated.head(15)
    top_positive = linear_detail.sort_values("Coefficient", ascending=False).head(10)
    top_negative = linear_detail.sort_values("Coefficient", ascending=True).head(10)

    lines = [
        "FEATURE IMPORTANCE AND LINEAR COEFFICIENT REPORT",
        "=" * 92,
        "Source:",
        "- Existing fitted Stage 7 pipelines.",
        "- Held-out test set from the unchanged 80:20 split.",
        "- random_state=42 for permutation importance.",
        "- 10 permutation repeats.",
        "- Negative RMSE permutation scoring; the complete original-column",
        "  input space was permuted.",
        "",
        "A. DECISION TREE BUILT-IN FEATURE IMPORTANCE",
        "-" * 92,
        "Top original features aggregated by summing impurity importance:",
        "| Original feature | Importance | Importance % |",
        "| --- | ---: | ---: |",
    ]
    for _, row in top_tree.iterrows():
        lines.append(
            f"| {row['Original feature']} | {row['Importance']:.8f} | "
            f"{row['Importance percentage']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "The Decision Tree uses impurity-based importance over 1,370",
            "transformed features. One-hot categories and individual cuisine",
            "tokens are separate transformed columns. Aggregating them to",
            "original column names is descriptive and can still be affected",
            "by high-cardinality encoding. Impurity importance is not causal",
            "and can be unstable or biased toward features with many split",
            "opportunities.",
            "",
            "B. LINEAR REGISTRATION COEFFICIENT ANALYSIS",
            "-" * 92,
            f"Linear Regression intercept: {linear_intercept:.8f}",
            "All numeric features enter after StandardScaler. One-hot features",
            "are zero/one indicator columns. Cuisine features are individual",
            "multi-label indicators.",
            "",
            "Largest positive transformed coefficients:",
            "| Transformed feature | Original feature | Coefficient |",
            "| --- | --- | ---: |",
        ]
    )
    for _, row in top_positive.iterrows():
        lines.append(
            f"| {row['Transformed feature']} | {row['Original feature']} | "
            f"{row['Coefficient']:.8f} |"
        )
    lines.extend(
        [
            "",
            "Largest negative transformed coefficients:",
            "| Transformed feature | Original feature | Coefficient |",
            "| --- | --- | ---: |",
        ]
    )
    for _, row in top_negative.iterrows():
        lines.append(
            f"| {row['Transformed feature']} | {row['Original feature']} | "
            f"{row['Coefficient']:.8f} |"
        )
    lines.extend(
        [
            "",
            "Aggregated coefficient summaries by original feature:",
            "| Original feature | Sum of coefficients | Mean absolute coefficient | "
            "Largest absolute coefficient | Transformed count |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in linear_aggregated.head(15).iterrows():
        lines.append(
            f"| {row['Original feature']} | "
            f"{row['Sum_of_coefficients']:.8f} | "
            f"{row['Mean_absolute_coefficient']:.8f} | "
            f"{row['Largest_absolute_coefficient']:.8f} | "
            f"{int(row['Transformed_feature_count'])} |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "- Coefficients are conditional associations with the other encoded",
            "  predictors; they are not causal effects.",
            "- Scaled numeric coefficients are per-standard-deviation changes.",
            "- One-hot coefficients are relative to fitted category reference",
            "  interpretations and cannot be read independently for all categories",
            "  if the encoder's sparse/drop behavior changes.",
            "- Summing or averaging coefficients across categories or cuisine",
            "  indicators is an aggregation, not a native coefficient for the",
            "  original text feature.",
            "- Coefficients for one-hot categories should not be compared to",
            "  differently scaled numeric coefficients as if units were identical.",
            "",
            "C. TEST-SET PERMUTATION IMPORTANCE",
            "-" * 92,
        ]
    )
    for model_name, frame in permutation.items():
        lines.extend(
            [
                f"{model_name}:",
                "| Original feature | Mean importance | Standard deviation |",
                "| --- | ---: | ---: |",
            ]
        )
        for _, row in frame.head(15).iterrows():
            lines.append(
                f"| {row['Original feature']} | "
                f"{row['Mean importance']:.8f} | "
                f"{row['Standard deviation']:.8f} |"
            )
    lines.extend(
        [
            "",
            "Permutation importance is a descriptive held-out result.",
            "It reports how much neg-RMSE changes when an original input column",
            "is randomly permuted. Positive values indicate that randomisation",
            "decreases score; negative values can occur from noise or collinearity.",
            "This analysis was not used to select or remove predictors.",
            "",
        ]
    )
    return "\n".join(lines)
