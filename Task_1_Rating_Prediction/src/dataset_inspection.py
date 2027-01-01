"""Inspect a Task 1 dataset and save a text report with initial visualizations."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
REPORT_DIR = PROJECT_DIR / "outputs" / "reports"
GRAPH_DIR = PROJECT_DIR / "outputs" / "graphs"
GRAPH_NAMES = (
    "target_distribution.png",
    "missing_values.png",
    "numerical_distributions.png",
    "categorical_summaries.png",
)


def load_dataset(dataset_path: Path | None) -> tuple[Path, pd.DataFrame]:
    if dataset_path is None:
        candidates = sorted(
            path
            for path in RAW_DIR.iterdir()
            if path.is_file() and path.suffix.casefold() == ".csv"
        )
        if len(candidates) != 1:
            raise ValueError(
                f"Expected exactly one CSV file in {RAW_DIR}; found "
                f"{len(candidates)}. Pass --dataset to select one."
            )
        dataset_path = candidates[0]
    elif not dataset_path.is_absolute():
        dataset_path = (PROJECT_DIR / dataset_path).resolve()

    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    if dataset_path.suffix.casefold() != ".csv":
        raise ValueError(f"Only CSV datasets are supported: {dataset_path.name}")

    return dataset_path, pd.read_csv(dataset_path)


def find_target_candidates(columns: list[str]) -> list[str]:
    candidates = []
    for column in columns:
        normalized = re.sub(r"[_-]+", " ", str(column).casefold()).strip()
        if re.search(r"\b(rating|score|stars?)\b", normalized) and not re.search(
            r"\b(color|colour|text|label|category|class)\b", normalized
        ):
            candidates.append(column)
    return candidates


def is_rating_derived(
    frame: pd.DataFrame, target: str | None, column: str
) -> tuple[bool, str]:
    normalized = str(column).casefold()
    name_indicates_derived = bool(
        re.search(r"\b(rating|score|target|label)\b", normalized)
    )
    if target is None:
        return (
            name_indicates_derived,
            "column name indicates a rating/score/label"
            if name_indicates_derived
            else "",
        )

    paired = frame[[target, column]].dropna()
    if paired.empty or paired[column].nunique() <= 1:
        return (
            name_indicates_derived,
            "column name indicates a rating/score/label"
            if name_indicates_derived
            else "",
        )
    if paired[column].nunique() > 50:
        return (
            name_indicates_derived,
            "column name indicates a rating/score/label"
            if name_indicates_derived
            else "",
        )

    values_per_rating = paired.groupby(target, dropna=True)[column].nunique()
    if not values_per_rating.empty and values_per_rating.le(1).all():
        mapping_reason = "each observed target value maps to one value in this column"
        if name_indicates_derived:
            return True, f"rating/score-like column name; {mapping_reason}"
        return True, mapping_reason
    return (
        name_indicates_derived,
        "column name indicates a rating/score/label"
        if name_indicates_derived
        else "",
    )


def plot_label(value: object) -> str:
    return str(value).replace("\ufffd", "[replacement character]")


def format_target_distribution(series: pd.Series) -> str:
    counts = series.value_counts(dropna=False, sort=False)
    return counts.to_string()


def build_report(
    dataset_path: Path,
    frame: pd.DataFrame,
    target: str | None,
    candidates: list[str],
    numeric_columns: list[str],
    categorical_columns: list[str],
    leakage: dict[str, str],
    possible_inputs: list[str],
    identifier_like: list[str],
) -> str:
    missing_count = frame.isna().sum()
    missing_percent = missing_count.div(len(frame)).mul(100)
    missing_table = pd.DataFrame(
        {"Missing": missing_count, "Missing %": missing_percent.round(2)}
    )
    replacement_counts = {
        str(column): int(
            frame[column]
            .astype("string")
            .str.contains("\ufffd", regex=False, na=False)
            .sum()
        )
        for column in frame.columns
        if not pd.api.types.is_numeric_dtype(frame[column])
        and frame[column]
        .astype("string")
        .str.contains("\ufffd", regex=False, na=False)
        .any()
    }
    categorical_unique = pd.DataFrame(
        {
            "Unique values": {
                column: frame[column].nunique(dropna=True)
                for column in categorical_columns
            }
        }
    )
    constant_columns = [
        str(column) for column in frame.columns if frame[column].nunique(dropna=False) <= 1
    ]
    if target is not None:
        target_series = frame[target]
        target_missing = int(target_series.isna().sum())
        if pd.api.types.is_numeric_dtype(target_series):
            minimum = target_series.min()
            maximum = target_series.max()
            out_of_scale = target_series.notna() & (
                (target_series < 0) | (target_series > 5)
            )
            scale_finding = (
                "Diagnostic range used: 0–5, based on a conventional restaurant "
                "rating scale; confirm against the project rubric. "
                f"Values outside that range: {int(out_of_scale.sum())}."
            )
            zero_count = int((target_series == 0).sum())
            zero_mask = target_series.eq(0)
            unusual = (
                f"Zero-valued target records: {zero_count}. A zero may represent "
                "a special 'not rated' code; this inspection does not recode it."
            )
            zero_label_notes = []
            if zero_count:
                for column in frame.columns:
                    if column == target or not re.search(
                        r"\b(rating|text|label|status)\b",
                        str(column).casefold(),
                    ):
                        continue
                    labels = frame.loc[zero_mask, column].dropna().value_counts()
                    if labels.empty:
                        continue
                    label = labels.index[0]
                    if re.search(r"\bnot\s*rated\b|unrated", str(label).casefold()):
                        zero_label_notes.append(
                            f"{column}={label!r} for {int(labels.iloc[0])}/"
                            f"{zero_count} zero-valued records"
                        )
            if zero_label_notes:
                unusual += "\nObserved label association: " + "; ".join(
                    zero_label_notes
                )
        else:
            minimum = maximum = "not applicable (non-numeric target)"
            scale_finding = "No numeric range check applied."
            unusual = "No numeric out-of-range check applied."
        target_section = (
            f"Selected potential target: {target}\n"
            f"Selection basis: unique column name matching rating/score/stars "
            f"terms after excluding label-like names.\n"
            f"Candidate target columns: {candidates}\n"
            f"Data type: {target_series.dtype}\n"
            f"Minimum: {minimum}\n"
            f"Maximum: {maximum}\n"
            f"Missing values: {target_missing} "
            f"({target_missing / len(frame) * 100:.2f}%)\n"
            f"Scale diagnostic: {scale_finding}\n"
            f"Other unusual-value diagnostic: {unusual}\n"
            f"Value distribution (including missing values):\n"
            f"{format_target_distribution(target_series)}"
        )
    else:
        target_section = (
            "No potential target was selected automatically.\n"
            f"Name-based candidates: {candidates or 'none'}\n"
            "Review the schema and specify the intended target before modeling."
        )

    leakage_section = (
        "\n".join(f"- {name}: {reason}" for name, reason in leakage.items())
        if leakage
        else "No rating-derived columns were detected by the name/mapping checks."
    )
    input_section = "\n".join(f"- {column}" for column in possible_inputs) or "None"

    return "\n".join(
        [
            "DATASET INSPECTION REPORT",
            "=" * 80,
            f"Dataset filename: {dataset_path.name}",
            f"Dataset format: CSV ({dataset_path.suffix.casefold()})",
            f"Dataset path: {dataset_path}",
            f"Rows: {len(frame)}",
            f"Columns: {len(frame.columns)}",
            "",
            "COLUMN NAMES",
            "-" * 80,
            ", ".join(map(str, frame.columns)),
            "",
            "FIRST 10 RECORDS",
            "-" * 80,
            frame.head(10).to_string(index=False, max_cols=None),
            "",
            "DATA TYPES",
            "-" * 80,
            frame.dtypes.to_string(),
            "",
            "STATISTICAL SUMMARY",
            "-" * 80,
            frame.describe(include="all").to_string(),
            "",
            "MISSING VALUES BY COLUMN",
            "-" * 80,
            missing_table.to_string(),
            f"\nTotal missing cells: {int(missing_count.sum())}",
            "",
            f"Duplicate rows (exact full-row matches after the first): "
            f"{int(frame.duplicated().sum())}",
            "",
            "TEXT ENCODING / REPLACEMENT-CHARACTER CHECK",
            "-" * 80,
            (
                "Cells containing U+FFFD (replacement character): "
                + ", ".join(
                    f"{column}: {count}"
                    for column, count in replacement_counts.items()
                )
                + f"\nTotal affected cells: {sum(replacement_counts.values())}"
                if replacement_counts
                else "No U+FFFD replacement characters detected."
            ),
            "",
            "UNIQUE VALUE COUNTS FOR CATEGORICAL COLUMNS",
            "-" * 80,
            categorical_unique.to_string()
            if not categorical_unique.empty
            else "No categorical columns identified.",
            "",
            "FEATURE TYPE IDENTIFICATION",
            "-" * 80,
            f"Numerical columns: {numeric_columns or 'none'}",
            f"Categorical/non-numerical columns: {categorical_columns or 'none'}",
            f"Constant columns (no observed variation): "
            f"{constant_columns or 'none'}",
            "",
            "POTENTIAL TARGET EXAMINATION",
            "-" * 80,
            target_section,
            "",
            "POSSIBLE INPUT FEATURES",
            "-" * 80,
            "These are non-target columns not flagged as rating-derived. Their "
            "usefulness and availability at prediction time still require review.",
            input_section,
            f"Identity-like or high-cardinality fields to review: "
            f"{identifier_like or 'none'}",
            "",
            "POSSIBLE LEAKAGE / AVAILABILITY RISKS",
            "-" * 80,
            leakage_section,
            "- Identifier-like or high-cardinality text fields can encourage "
            "memorization and should be assessed before use.",
            "- Votes/count fields may reflect information collected after or "
            "alongside ratings; confirm prediction-time availability.",
            "",
            "VISUALIZATIONS",
            "-" * 80,
            *(f"{name}" for name in GRAPH_NAMES),
            "",
            "Inspection is read-only: no records were cleaned, transformed, or "
            "used to train a model.",
            "",
        ]
    )


def save_target_plot(frame: pd.DataFrame, target: str | None, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 6))
    if target is None:
        axis.text(0.5, 0.5, "No target candidate identified", ha="center", va="center")
        axis.set_axis_off()
    elif pd.api.types.is_numeric_dtype(frame[target]):
        counts = frame[target].value_counts(dropna=False).sort_index()
        axis.bar([plot_label(value) for value in counts.index], counts.values)
        axis.set_xlabel(target)
        axis.set_ylabel("Record count")
        axis.tick_params(axis="x", rotation=45)
    else:
        counts = frame[target].value_counts(dropna=False).head(30)
        sns.barplot(
            x=counts.values,
            y=[plot_label(value) for value in counts.index],
            ax=axis,
        )
        axis.set_xlabel("Record count")
        axis.set_ylabel(target)
    axis.set_title(f"Target distribution: {target or 'not identified'}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_missing_plot(frame: pd.DataFrame, path: Path) -> None:
    missing = frame.isna().sum().sort_values()
    fig, axis = plt.subplots(figsize=(11, max(5, len(missing) * 0.28)))
    if int(missing.sum()) == 0:
        axis.text(0.5, 0.5, "No missing values detected", ha="center", va="center")
        axis.set_axis_off()
    else:
        axis.barh(missing.index.astype(str), missing.values)
        axis.set_xlabel("Missing value count")
        axis.set_ylabel("Column")
    axis.set_title("Missing values by column")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_numeric_plot(
    frame: pd.DataFrame, columns: list[str], path: Path
) -> None:
    selected = columns[:12]
    if not selected:
        fig, axis = plt.subplots(figsize=(8, 4))
        axis.text(0.5, 0.5, "No numerical columns to plot", ha="center", va="center")
        axis.set_axis_off()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    rows = (len(selected) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(15, 4 * rows), squeeze=False)
    for axis, column in zip(axes.flat, selected):
        sns.histplot(data=frame, x=column, ax=axis, bins="auto")
        axis.set_title(column)
    for axis in axes.flat[len(selected) :]:
        axis.set_visible(False)
    fig.suptitle("Numerical feature distributions", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_categorical_plot(
    frame: pd.DataFrame, columns: list[str], path: Path
) -> None:
    selected = [
        column
        for column in columns
        if 2 <= frame[column].nunique(dropna=True) <= 20
    ][:6]
    if not selected:
        fig, axis = plt.subplots(figsize=(8, 4))
        axis.text(
            0.5, 0.5, "No categorical columns with 2–20 values", ha="center", va="center"
        )
        axis.set_axis_off()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    fig, axes = plt.subplots(
        len(selected), 1, figsize=(11, max(4, 3 * len(selected))), squeeze=False
    )
    for axis, column in zip(axes.flat, selected):
        counts = frame[column].value_counts(dropna=False).head(12)
        labels = [plot_label(value)[:40] for value in counts.index]
        axis.barh(labels[::-1], counts.values[::-1])
        axis.set_title(column)
        axis.set_xlabel("Record count")
    fig.suptitle("Categorical feature summaries", y=1.005)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        help="CSV file to inspect; defaults to the only CSV in data/raw.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing the report and visualization files if they exist.",
    )
    args = parser.parse_args()

    dataset_path, frame = load_dataset(args.dataset)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "dataset_inspection.txt"
    output_paths = [report_path, *(GRAPH_DIR / name for name in GRAPH_NAMES)]
    existing = [path for path in output_paths if path.exists()]
    if existing and not args.overwrite:
        names = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"Refusing to overwrite existing output(s): {names}. "
            "Review them or rerun with --overwrite."
        )

    numeric_columns = [
        column
        for column in frame.columns
        if pd.api.types.is_numeric_dtype(frame[column])
    ]
    categorical_columns = [
        column for column in frame.columns if column not in numeric_columns
    ]
    candidates = find_target_candidates(list(frame.columns))
    target = candidates[0] if len(candidates) == 1 else None
    leakage: dict[str, str] = {}
    if target is not None:
        for column in frame.columns:
            if column == target:
                continue
            flagged, reason = is_rating_derived(frame, target, column)
            if flagged:
                leakage[str(column)] = reason
    constant_columns = {
        str(column) for column in frame.columns if frame[column].nunique(dropna=False) <= 1
    }
    possible_inputs = [
        str(column)
        for column in frame.columns
        if column != target
        and str(column) not in leakage
        and str(column) not in constant_columns
    ]
    identifier_like = [
        str(column)
        for column in frame.columns
        if re.search(
            r"\b(id|identifier|uuid|name|address)\b", str(column).casefold()
        )
        or (
            column in categorical_columns
            and frame[column].nunique(dropna=True) > 50
        )
    ]
    report = build_report(
        dataset_path,
        frame,
        target,
        candidates,
        list(map(str, numeric_columns)),
        list(map(str, categorical_columns)),
        leakage,
        possible_inputs,
        identifier_like,
    )

    sns.set_theme(style="whitegrid")
    save_target_plot(frame, target, GRAPH_DIR / GRAPH_NAMES[0])
    save_missing_plot(frame, GRAPH_DIR / GRAPH_NAMES[1])
    save_numeric_plot(
        frame,
        [column for column in numeric_columns if column != target],
        GRAPH_DIR / GRAPH_NAMES[2],
    )
    save_categorical_plot(frame, categorical_columns, GRAPH_DIR / GRAPH_NAMES[3])
    report_path.write_text(report, encoding="utf-8")

    print(f"Dataset: {dataset_path.name} ({len(frame)} rows x {len(frame.columns)} columns)")
    print(f"Potential target: {target or 'not selected'}")
    print(f"Report: {report_path}")
    for path in output_paths[1:]:
        print(f"Visualization: {path}")


if __name__ == "__main__":
    main()
