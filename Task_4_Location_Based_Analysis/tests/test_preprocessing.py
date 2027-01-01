"""Tests for Task 4 dataset preprocessing."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.preprocessing import (  # noqa: E402
    CLEANED_PATH,
    GEO_VALID_PATH,
    EXPECTED_SHA256,
    METADATA_PATH,
    RAW_DATA_PATH,
    RATED_PATH,
    load_raw_dataset,
    prepare_geographic_datasets,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()


def test_raw_dataset_integrity_and_hash():
    assert RAW_DATA_PATH.is_file()
    assert sha256_file(RAW_DATA_PATH).upper() == EXPECTED_SHA256

    raw, dataset_hash = load_raw_dataset()
    assert raw.shape == (9551, 21)
    assert dataset_hash.upper() == EXPECTED_SHA256


def test_restaurant_ids_unique():
    raw, _ = load_raw_dataset()
    assert raw["Restaurant ID"].is_unique
    assert raw["Restaurant ID"].notna().all()


def test_coordinate_validity_and_zero_exclusion():
    raw, _ = load_raw_dataset()
    cleaned, geo_valid, _, metadata = prepare_geographic_datasets(raw)

    assert len(cleaned) == 9551
    assert len(geo_valid) == 9052
    assert metadata["exact_zero_coordinate_row_count"] == 497
    assert metadata["partial_zero_coordinate_row_count"] == 2
    assert metadata["invalid_coordinate_row_count"] == 499

    assert geo_valid["Latitude"].gt(0).any() or geo_valid["Latitude"].lt(0).any()
    assert geo_valid["Latitude"].ne(0).all()
    assert geo_valid["Longitude"].ne(0).all()
    assert geo_valid["Latitude"].between(-90, 90).all()
    assert geo_valid["Longitude"].between(-180, 180).all()


def test_unrated_rating_handling():
    raw, _ = load_raw_dataset()
    _, _, rated, metadata = prepare_geographic_datasets(raw)

    assert len(rated) == 7403
    assert rated["Aggregate rating"].gt(0).all()
    assert (raw["Aggregate rating"] == 0).sum() == 2148
    assert rated["Rated"].all()
    assert metadata["rated_output_row_count"] == 7403


def test_processed_outputs_exist_with_correct_dimensions():
    assert CLEANED_PATH.is_file()
    assert GEO_VALID_PATH.is_file()
    assert RATED_PATH.is_file()
    assert METADATA_PATH.is_file()

    cleaned = pd.read_csv(CLEANED_PATH)
    geo_valid = pd.read_csv(GEO_VALID_PATH)
    rated = pd.read_csv(RATED_PATH)

    assert cleaned.shape[0] == 9551
    assert geo_valid.shape[0] == 9052
    assert rated.shape[0] == 7403
    assert cleaned["Restaurant ID"].is_unique
    assert geo_valid["Restaurant ID"].is_unique
    assert rated["Restaurant ID"].is_unique
