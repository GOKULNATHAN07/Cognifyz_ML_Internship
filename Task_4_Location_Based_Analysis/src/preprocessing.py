"""Preprocessing for the Task 4 location-based analysis."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = PROJECT_DIR.parent
ORIGINAL_SOURCE_PATH = (
    WORKSPACE_DIR
    / "Task_1_Rating_Prediction"
    / "data"
    / "raw"
    / "Dataset .csv"
)
RAW_DATA_PATH = PROJECT_DIR / "data" / "raw" / "Dataset .csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
CLEANED_PATH = PROCESSED_DIR / "restaurants_cleaned.csv"
GEO_VALID_PATH = PROCESSED_DIR / "restaurants_geo_valid.csv"
RATED_PATH = PROCESSED_DIR / "restaurants_rated.csv"
METADATA_PATH = PROCESSED_DIR / "location_metadata.json"

EXPECTED_SHA256 = "A6DD60A62021BF7E227A7998EB242B40E11B1919C0EB7D4039B1893C541BF33D"
REQUIRED_COLUMNS = frozenset(
    {
        "Restaurant ID",
        "City",
        "Locality",
        "Locality Verbose",
        "Latitude",
        "Longitude",
        "Aggregate rating",
        "Average Cost for two",
        "Currency",
    }
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_dataset(path: Path | str = RAW_DATA_PATH) -> tuple[pd.DataFrame, str]:
    dataset_path = Path(path).resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Raw dataset not found: {dataset_path}")

    dataset_hash = sha256_file(dataset_path)
    if dataset_hash.upper() != EXPECTED_SHA256:
        raise ValueError(
            f"Raw dataset hash mismatch: {dataset_hash}. "
            f"Expected {EXPECTED_SHA256.lower()}."
        )

    try:
        frame = pd.read_csv(dataset_path, encoding="utf-8-sig", encoding_errors="strict")
    except (UnicodeDecodeError, pd.errors.ParserError, OSError) as error:
        raise RuntimeError(f"Unable to load raw dataset {dataset_path}: {error}") from error

    if frame.empty:
        raise ValueError("Raw dataset is empty.")

    missing_columns = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    if not frame["Restaurant ID"].is_unique:
        raise ValueError("Restaurant ID values must be unique.")

    return frame, dataset_hash


def prepare_geographic_datasets(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    cleaned = raw.copy()

    latitude = pd.to_numeric(cleaned["Latitude"], errors="coerce")
    longitude = pd.to_numeric(cleaned["Longitude"], errors="coerce")

    latitude_valid_range = latitude.between(-90, 90)
    longitude_valid_range = longitude.between(-180, 180)
    latitude_present = latitude.notna()
    longitude_present = longitude.notna()
    latitude_nonzero = latitude.ne(0)
    longitude_nonzero = longitude.ne(0)

    geographic_valid = (
        latitude_present
        & longitude_present
        & latitude_valid_range
        & longitude_valid_range
        & latitude_nonzero
        & longitude_nonzero
    )
    cleaned["Geographic Valid"] = geographic_valid
    cleaned["Rated"] = cleaned["Aggregate rating"].gt(0)

    geo_valid = cleaned.loc[geographic_valid].copy()
    rated = cleaned.loc[cleaned["Rated"]].copy()

    exact_zero = latitude.eq(0) & longitude.eq(0)
    partial_zero = (
        latitude.eq(0) ^ longitude.eq(0)
    ) & (latitude.eq(0) | longitude.eq(0))

    invalid_coordinates = ~(
        latitude_present
        & longitude_present
        & latitude_valid_range
        & longitude_valid_range
        & latitude_nonzero
        & longitude_nonzero
    )

    missing_values = {
        column: int(count)
        for column, count in cleaned.isna().sum().items()
        if int(count) > 0
    }

    metadata: dict[str, object] = {
        "input_row_count": int(len(raw)),
        "cleaned_output_row_count": int(len(cleaned)),
        "geo_valid_output_row_count": int(len(geo_valid)),
        "rated_output_row_count": int(len(rated)),
        "invalid_coordinate_row_count": int(invalid_coordinates.sum()),
        "exact_zero_coordinate_row_count": int(exact_zero.sum()),
        "partial_zero_coordinate_row_count": int(partial_zero.sum()),
        "missing_values": missing_values,
        "preprocessing_rules": [
            "Preserve every original record in restaurants_cleaned.csv.",
            "Latitude and longitude must both be numeric.",
            "Latitude must be within -90 through 90.",
            "Longitude must be within -180 through 180.",
            "Latitude and longitude must both be nonzero.",
            "Add Geographic Valid to the cleaned data.",
            "Preserve original Restaurant ID values.",
            "Create a separate rated-only dataset where Aggregate rating is greater than zero.",
            "Treat Aggregate rating equal to zero as unrated.",
            "Do not convert or compare costs across currencies.",
            "Do not use Rating text, Rating color or Votes as predictive features.",
        ],
    }

    return cleaned, geo_valid, rated, metadata


def run_preprocessing(
    raw_path: Path | str = RAW_DATA_PATH,
) -> dict[str, object]:
    raw, dataset_hash = load_raw_dataset(raw_path)
    cleaned, geo_valid, rated, metadata = prepare_geographic_datasets(raw)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEANED_PATH, index=False, encoding="utf-8")
    geo_valid.to_csv(GEO_VALID_PATH, index=False, encoding="utf-8")
    rated.to_csv(RATED_PATH, index=False, encoding="utf-8")

    metadata["dataset_sha256"] = dataset_hash
    metadata["original_source_dataset"] = str(ORIGINAL_SOURCE_PATH.resolve())
    metadata["raw_dataset_copy"] = str(Path(raw_path).resolve())
    metadata["cleaned_output_path"] = str(CLEANED_PATH)
    metadata["geo_valid_output_path"] = str(GEO_VALID_PATH)
    metadata["rated_output_path"] = str(RATED_PATH)

    with METADATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    return metadata


if __name__ == "__main__":
    result = run_preprocessing()
    print(json.dumps(result, indent=2, ensure_ascii=False))
