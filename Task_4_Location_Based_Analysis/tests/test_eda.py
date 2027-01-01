"""Tests for Task 4 exploratory data analysis."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src import eda

RAW_PATH = PROJECT_DIR / "data" / "raw" / "Dataset .csv"
EXPECTED_HASH = "A6DD60A62021BF7E227A7998EB242B40E11B1919C0EB7D4039B1893C541BF33D"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def test_eda_module_imports():
    cleaned, geo_valid, rated = eda.load_eda_datasets()
    assert len(cleaned) == 9551
    assert len(geo_valid) == 9052
    assert len(rated) == 7403


def test_country_and_city_summaries():
    cleaned, _, _ = eda.load_eda_datasets()
    country = eda.country_distribution(cleaned)
    cities = eda.top_cities(cleaned)
    assert country["Restaurant_Count"].sum() == 9551
    assert len(cities) == 15
    assert cities["Restaurant_Count"].iloc[0] == 5473


def test_locality_summary():
    cleaned, _, _ = eda.load_eda_datasets()
    localities = eda.top_localities(cleaned)
    assert len(localities) == 15
    assert localities["Restaurant_Count"].iloc[0] == 122


def test_rated_only_and_minimum_sample():
    _, _, rated = eda.load_eda_datasets()
    city_ratings = eda.city_average_ratings(rated)
    locality_ratings = eda.locality_average_ratings(rated)
    assert rated["Aggregate rating"].gt(0).all()
    assert (city_ratings["Sample_Count"] >= 20).all()
    assert (locality_ratings["Sample_Count"] >= 20).all()


def test_currency_separation():
    cleaned, _, _ = eda.load_eda_datasets()
    currencies = eda.currency_cost_summary(cleaned)
    assert currencies["Currency"].is_unique
    assert len(currencies) == 12
    assert currencies["Restaurant_Count"].sum() == 9551


def test_geographic_filtering():
    _, geo_valid, _ = eda.load_eda_datasets()
    assert len(geo_valid) == 9052
    assert geo_valid["Latitude"].ne(0).all()
    assert geo_valid["Longitude"].ne(0).all()
    assert geo_valid["Latitude"].between(-90, 90).all()
    assert geo_valid["Longitude"].between(-180, 180).all()


def test_graph_output_creation():
    cleaned, geo_valid, rated = eda.load_eda_datasets()
    graphs = eda.create_visualizations(cleaned, geo_valid, rated)
    assert len(graphs) == 11
    for graph in graphs.values():
        assert graph.is_file()
        assert graph.stat().st_size > 0


def test_raw_dataset_integrity():
    assert sha256_file(RAW_PATH).upper() == EXPECTED_HASH
