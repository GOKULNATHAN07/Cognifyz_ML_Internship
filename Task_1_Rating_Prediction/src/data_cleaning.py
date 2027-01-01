"""Create cleaned and rating-ready Task 1 datasets without changing the source."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Sequence, TypedDict

import pandas as pd
from pandas.testing import assert_frame_equal


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_DIR / "data" / "raw" / "Dataset .csv"
CLEANED_PATH = PROJECT_DIR / "data" / "processed" / "cleaned_restaurants.csv"
MODELLING_PATH = PROJECT_DIR / "data" / "processed" / "modelling_dataset.csv"
REPORT_PATH = PROJECT_DIR / "outputs" / "reports" / "data_cleaning_report.txt"

TARGET_COLUMN = "Aggregate rating"
CUISINE_COLUMN = "Cuisines"
SOURCE_EXPECTED_COLUMNS = (
    "Restaurant ID",
    "Restaurant Name",
    "Country Code",
    "City",
    "Address",
    "Locality",
    "Locality Verbose",
    "Longitude",
    "Latitude",
    "Cuisines",
    "Average Cost for two",
    "Currency",
    "Has Table booking",
    "Has Online delivery",
    "Is delivering now",
    "Switch to order menu",
    "Price range",
    "Aggregate rating",
    "Rating color",
    "Rating text",
    "Votes",
)
EXCLUDED_INPUT_REASONS = {
    "Restaurant ID": "Identifier; risks memorizing individual restaurants.",
    "Restaurant Name": "High-cardinality identity/brand proxy; excluded from baseline.",
    "Address": "Near-unique location text and identity proxy.",
    "Locality Verbose": "Redundant hierarchy overlapping City and Locality.",
    "Switch to order menu": "Constant in the inspected source; no variation to learn.",
    "Rating text": "Target-derived rating descriptor; direct leakage.",
    "Rating color": "Target-derived rating band; direct leakage.",
    "Votes": "May accumulate after ratings; prediction-time availability is unverified.",
}


class ZeroCostInfo(TypedDict):
    count: int
    grouped_counts: dict[str, dict[object, int]]
    records: pd.DataFrame
    negative_count: int


def load_original(path: Path = DEFAULT_SOURCE) -> tuple[pd.DataFrame, bytes]:
    """Load the source as UTF-8 and return its exact bytes for integrity checks."""
    try:
        source_bytes = path.read_bytes()
        source_bytes.decode("utf-8-sig", errors="strict")
        frame = pd.read_csv(
            path,
            encoding="utf-8-sig",
            encoding_errors="strict",
        )
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise RuntimeError(f"Unable to load source dataset {path}: {error}") from error
    validate_required_columns(frame)
    if frame.empty:
        raise ValueError(f"Source dataset is empty: {path}")
    return frame, source_bytes


def validate_required_columns(frame: pd.DataFrame) -> None:
    """Ensure the approved cleaning and feature decisions match the input schema."""
    missing = [column for column in SOURCE_EXPECTED_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def clean_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Return all source records, filling only missing Cuisines with ``Unknown``."""
    validate_required_columns(frame)
    cleaned = frame.copy(deep=True)
    cleaned[CUISINE_COLUMN] = cleaned[CUISINE_COLUMN].fillna("Unknown")
    if len(cleaned) != len(frame) or list(cleaned.columns) != list(frame.columns):
        raise RuntimeError("Cleaning unexpectedly changed the source shape or columns.")
    return cleaned


def create_modelling_dataset(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Select positive-rated rows and remove only the approved non-input columns."""
    validate_required_columns(cleaned)
    if not pd.api.types.is_numeric_dtype(cleaned[TARGET_COLUMN]):
        raise TypeError(f"{TARGET_COLUMN} must be numeric for regression.")
    input_columns = [
        column
        for column in cleaned.columns
        if column not in EXCLUDED_INPUT_REASONS
    ]
    modelling = cleaned.loc[cleaned[TARGET_COLUMN].gt(0), input_columns].copy()
    if TARGET_COLUMN not in modelling.columns:
        raise RuntimeError("The target column must remain in the modelling dataset.")
    return modelling


def investigate_zero_costs(cleaned: pd.DataFrame) -> ZeroCostInfo:
    """Summarize zero-cost rows and related attributes without changing them."""
    cost_column = "Average Cost for two"
    if cost_column not in cleaned:
        raise ValueError(f"Dataset is missing required column: {cost_column}")
    zero_rows = cleaned.loc[cleaned[cost_column].eq(0)].copy()
    group_columns = ["Currency", "City", "Cuisines", "Price range", TARGET_COLUMN]
    grouped_counts: dict[str, dict[object, int]] = {
        column: {
            key: int(value)
            for key, value in zero_rows[column].value_counts(dropna=False).items()
        }
        for column in group_columns
        if column in zero_rows.columns
    }
    return {
        "count": len(zero_rows),
        "grouped_counts": grouped_counts,
        "records": zero_rows,
        "negative_count": int(cleaned[cost_column].lt(0).sum()),
    }


def sha256(source_bytes: bytes) -> str:
    """Return the SHA-256 digest of exact source bytes."""
    return hashlib.sha256(source_bytes).hexdigest()


def _format_counts(counts: dict[object, int]) -> str:
    if not counts:
        return "  (none)"
    return "\n".join(f"  - {value!r}: {count}" for value, count in counts.items())


def build_cleaning_report(
    source_path: Path,
    source_bytes: bytes,
    original: pd.DataFrame,
    cleaned: pd.DataFrame,
    modelling: pd.DataFrame,
    zero_cost_info: ZeroCostInfo,
) -> str:
    """Build the decision and verification report from observed frame values."""
    missing_cuisines = int(original[CUISINE_COLUMN].isna().sum())
    target = pd.to_numeric(original[TARGET_COLUMN], errors="raise")
    unrated_count = int(target.eq(0).sum())
    positive_count = int(target.gt(0).sum())
    unicode_cells = sum(
        int(
            original[column]
            .astype("string")
            .str.contains("\ufffd", regex=False, na=False)
            .sum()
        )
        for column in original.select_dtypes(include=["object", "string"]).columns
    )
    model_features = [
        column for column in modelling.columns if column != TARGET_COLUMN
    ]
    zero_records = zero_cost_info["records"]
    display_columns = [
        column
        for column in (
            "Restaurant Name",
            "Currency",
            "City",
            "Cuisines",
            "Price range",
            TARGET_COLUMN,
        )
        if column in zero_records.columns
    ]
    zero_record_table = (
        zero_records[display_columns]
        .to_string(index=False, max_rows=30)
        if not zero_records.empty
        else "No zero-cost records."
    )

    sections = [
        "DATA CLEANING AND MODELLING DATASET REPORT",
        "=" * 88,
        f"Source file: {source_path.name}",
        f"Source SHA-256: {sha256(source_bytes)}",
        f"Original dataset shape: {original.shape[0]} rows x {original.shape[1]} columns",
        f"Cleaned dataset shape: {cleaned.shape[0]} rows x {cleaned.shape[1]} columns",
        f"Modelling dataset shape: {modelling.shape[0]} rows x {modelling.shape[1]} columns",
        f"Unrated records excluded only from modelling dataset: {unrated_count}",
        f"Positive-rated records retained for modelling: {positive_count}",
        "",
        "CLEANING OPERATIONS",
        "-" * 88,
        f"Missing {CUISINE_COLUMN} values before cleaning: {missing_cuisines}",
        f"Missing {CUISINE_COLUMN} values after cleaning: "
        f"{int(cleaned[CUISINE_COLUMN].isna().sum())}",
        'Only missing Cuisines values were filled with "Unknown". The cleaned '
        "dataset retains every source record, the original target values "
        "(including zero), column order, and all other source values.",
        "The original CSV was read-only and is not modified.",
        "",
        "MODELLING DATASET",
        "-" * 88,
        f"Target: {TARGET_COLUMN} (numeric regression target; retained in output, "
        "never included among predictors).",
        "Target minimum in modelling data: "
        f"{modelling[TARGET_COLUMN].min() if not modelling.empty else 'not available'}",
        "Target maximum in modelling data: "
        f"{modelling[TARGET_COLUMN].max() if not modelling.empty else 'not available'}",
        "Final predictor feature list:",
        *[f"  - {feature}" for feature in model_features],
        "Excluded from model inputs:",
        *[
            f"  - {column}: {reason}"
            for column, reason in EXCLUDED_INPUT_REASONS.items()
        ],
        "No train/test split was created. No outliers or Unicode-containing "
        "records were removed.",
        "",
        "ZERO-COST INVESTIGATION",
        "-" * 88,
        f"Zero values in Average Cost for two: {zero_cost_info['count']}",
        f"Negative cost values: {zero_cost_info['negative_count']}",
        "Observed zero-cost counts by relevant attributes:",
        *[
            f"{column}:\n{_format_counts(counts)}"
            for column, counts in zero_cost_info["grouped_counts"].items()
        ],
        "Representative/all zero-cost records (up to 30):",
        zero_record_table,
        "Zero costs are retained as recorded and were not converted to missing.",
        "",
        "UNICODE HANDLING",
        "-" * 88,
        f"Source cells containing U+FFFD replacement characters: {unicode_cells}",
        "Replacement characters were preserved verbatim; original text was not "
        "guessed or fabricated.",
        "",
        "VALIDATION SUMMARY",
        "-" * 88,
        f"Original shape: {original.shape}; cleaned shape: {cleaned.shape}.",
        f"Modelling target zero count: "
        f"{int(modelling[TARGET_COLUMN].eq(0).sum()) if not modelling.empty else 0}.",
        f"Modelling target missing count: {int(modelling[TARGET_COLUMN].isna().sum())}.",
        f"Remaining missing values in cleaned dataset: "
        f"{int(cleaned.isna().sum().sum())}.",
    ]
    return "\n".join(sections) + "\n"


def _assert_round_trip(expected: pd.DataFrame, path: Path) -> None:
    reread = pd.read_csv(
        path,
        encoding="utf-8-sig",
        encoding_errors="strict",
    )
    try:
        assert_frame_equal(expected.reset_index(drop=True), reread, check_dtype=True)
    except AssertionError as error:
        raise RuntimeError(f"Saved dataset failed value-preservation check: {path}") from error


def run_cleaning(
    source_path: Path = DEFAULT_SOURCE, overwrite: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Write cleaned and modelling CSVs plus a report, without changing source."""
    source_path = source_path.resolve()
    original, source_bytes = load_original(source_path)
    original_hash = sha256(source_bytes)
    cleaned = clean_dataset(original)
    modelling = create_modelling_dataset(cleaned)
    zero_cost_info = investigate_zero_costs(cleaned)
    report = build_cleaning_report(
        source_path, source_bytes, original, cleaned, modelling, zero_cost_info
    )

    outputs = (CLEANED_PATH, MODELLING_PATH, REPORT_PATH)
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing output(s): "
            + ", ".join(str(path) for path in existing)
        )
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)

    try:
        cleaned.to_csv(CLEANED_PATH, index=False, encoding="utf-8-sig")
        modelling.to_csv(MODELLING_PATH, index=False, encoding="utf-8-sig")
        _assert_round_trip(cleaned, CLEANED_PATH)
        _assert_round_trip(modelling, MODELLING_PATH)
        REPORT_PATH.write_text(report, encoding="utf-8")
    except (OSError, UnicodeError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"Failed to write or verify preprocessing outputs: {error}") from error

    if sha256(source_path.read_bytes()) != original_hash:
        raise RuntimeError(f"Source CSV changed during cleaning: {source_path}")
    print(f"Source SHA-256: {original_hash}")
    print(f"Cleaned dataset: {CLEANED_PATH} ({cleaned.shape[0]} x {cleaned.shape[1]})")
    print(
        f"Modelling dataset: {MODELLING_PATH} "
        f"({modelling.shape[0]} x {modelling.shape[1]})"
    )
    print(f"Cleaning report: {REPORT_PATH}")
    return cleaned, modelling, report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Original source CSV (defaults to data/raw/Dataset .csv).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the cleaned outputs and cleaning report if they exist.",
    )
    args = parser.parse_args(argv)
    source_path = args.source if args.source.is_absolute() else PROJECT_DIR / args.source
    try:
        run_cleaning(source_path, overwrite=args.overwrite)
    except (FileExistsError, FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f"Data cleaning failed: {error}\n")


if __name__ == "__main__":
    main()
