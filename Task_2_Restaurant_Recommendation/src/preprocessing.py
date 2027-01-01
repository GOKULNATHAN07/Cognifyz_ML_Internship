"""Read and prepare restaurant data without modifying the raw source."""

from __future__ import annotations

import re
from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Dataset .csv"
REQUIRED_COLUMNS = (
    "Restaurant ID",
    "Restaurant Name",
    "City",
    "Locality",
    "Longitude",
    "Latitude",
    "Cuisines",
    "Has Table booking",
    "Has Online delivery",
    "Price range",
    "Aggregate rating",
)
VALID_PRICE_RANGES = (1, 2, 3, 4)


def validate_required_columns(frame: pd.DataFrame) -> None:
    """Raise a clear error if the frame lacks required source columns."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def validate_restaurant_ids(frame: pd.DataFrame) -> None:
    """Require every restaurant row to have a unique, non-missing ID."""
    ids = frame["Restaurant ID"]
    if ids.isna().any():
        raise ValueError("Restaurant ID contains missing values")
    if ids.duplicated().any():
        raise ValueError("Restaurant ID values must be unique")


def validate_price_range(values: pd.Series) -> pd.Series:
    """Return integer price ranges after validating values are in 1 through 4."""
    numeric = pd.to_numeric(values, errors="coerce")
    invalid = numeric.isna() | ~numeric.isin(VALID_PRICE_RANGES)
    if invalid.any():
        examples = values.loc[invalid].drop_duplicates().head(10).tolist()
        raise ValueError(
            "Price range must contain only non-missing values 1, 2, 3, or 4; "
            f"invalid examples: {examples}"
        )
    return numeric.astype("int64")


def normalize_text(value: object) -> str | None:
    """Trim, collapse whitespace, and case-fold text; retain missing values."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, Real) and not isfinite(float(value)):
        return None
    normalized = re.sub(r"\s+", " ", str(value)).strip().casefold()
    return normalized or None


def split_cuisines(value: object) -> list[str]:
    """Split comma-separated cuisines into normalized, unique tokens."""
    tokens: list[str] = []
    if normalize_text(value) is None:
        return tokens
    seen: set[str] = set()
    for raw_token in str(value).split(","):
        token = normalize_text(raw_token)
        if token is not None and token not in seen:
            tokens.append(token)
            seen.add(token)
    return tokens


def normalize_yes_no(value: object) -> object:
    """Normalize common boolean spellings to Yes/No, otherwise mark unavailable."""
    normalized = normalize_text(value)
    if normalized in {"yes", "y", "true", "1"}:
        return "Yes"
    if normalized in {"no", "n", "false", "0"}:
        return "No"
    return pd.NA


def _valid_coordinate_mask(frame: pd.DataFrame) -> pd.Series:
    longitude = pd.to_numeric(frame["Longitude"], errors="coerce")
    latitude = pd.to_numeric(frame["Latitude"], errors="coerce")
    in_range = longitude.between(-180, 180) & latitude.between(-90, 90)
    non_zero = (longitude != 0) & (latitude != 0)
    return in_range & non_zero


def load_raw_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the copied raw CSV and validate its required columns and IDs."""
    dataset_path = Path(path) if path is not None else DEFAULT_RAW_DATA_PATH
    frame = pd.read_csv(dataset_path)
    validate_required_columns(frame)
    validate_restaurant_ids(frame)
    return frame


def preprocess_restaurants(frame: pd.DataFrame) -> pd.DataFrame:
    """Prepare a copy of source rows for display and feature engineering."""
    validate_required_columns(frame)
    validate_restaurant_ids(frame)

    processed = frame.copy(deep=True)
    missing_cuisines = processed["Cuisines"].isna()
    processed["Cuisine missing"] = missing_cuisines
    processed["Cuisines"] = processed["Cuisines"].fillna("Unknown")
    processed["Cuisine tokens"] = [
        [] if was_missing else split_cuisines(value)
        for value, was_missing in zip(frame["Cuisines"], missing_cuisines)
    ]

    processed["City normalized"] = processed["City"].map(normalize_text)
    processed["Locality normalized"] = processed["Locality"].map(normalize_text)
    processed["Price range"] = validate_price_range(processed["Price range"])
    processed["Has Table booking"] = processed["Has Table booking"].map(normalize_yes_no)
    processed["Has Online delivery"] = processed["Has Online delivery"].map(
        normalize_yes_no
    )

    valid_coordinates = _valid_coordinate_mask(processed)
    processed["Coordinates available"] = valid_coordinates
    processed["Longitude for distance"] = pd.to_numeric(
        processed["Longitude"], errors="coerce"
    ).where(valid_coordinates, np.nan)
    processed["Latitude for distance"] = pd.to_numeric(
        processed["Latitude"], errors="coerce"
    ).where(valid_coordinates, np.nan)

    ratings = pd.to_numeric(processed["Aggregate rating"], errors="coerce")
    processed["Rating available"] = ratings.notna() & ratings.ne(0)
    processed["Aggregate rating"] = ratings.mask(ratings.eq(0), np.nan)

    return processed
