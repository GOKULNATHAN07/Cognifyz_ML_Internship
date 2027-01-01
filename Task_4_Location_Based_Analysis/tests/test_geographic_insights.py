"""Tests for Stage 6 geographic interpretation summaries."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src import geographic_insights as insights  # noqa: E402


def test_stage5_assignments_and_rating_join():
    clusters, merged = insights.load_insights_data()
    assert len(clusters) == 9052
    assert clusters["Restaurant ID"].is_unique
    assert merged["Restaurant ID"].is_unique
    assert merged.loc[merged["Rating_Available"], "Aggregate rating"].gt(0).all()
    assert merged.loc[~merged["Rating_Available"], "Aggregate rating"].isna().all()
    metrics = json.loads(insights.METRICS_PATH.read_text(encoding="utf-8"))
    assert int(metrics["cluster_count"]) == clusters.loc[
        clusters["Cluster_Label"].ne(-1), "Cluster_Label"
    ].nunique()
    assert int(metrics["noise_count"]) == int(clusters["Cluster_Label"].eq(-1).sum())
    assert int(merged["Rating_Available"].sum()) == 7188


def test_rating_summary_excludes_unrated_and_applies_threshold():
    frame = pd.DataFrame(
        {
            "Cluster_Label": [0, 0, 0, 1, 1, -1],
            "Restaurant ID": [1, 2, 3, 4, 5, 6],
            "Aggregate rating": [4.0, 0.0, 2.0, 5.0, None, None],
        }
    )
    summary = insights.cluster_rating_summary(frame, minimum_sample=2).set_index("Cluster_Label")
    assert summary.loc[0, "Rated_Count"] == 2
    assert summary.loc[0, "Unrated_Count"] == 1
    assert summary.loc[0, "Rated_Mean_Aggregate_Rating"] == 3.0
    assert summary.loc[0, "Rating_Sample_Sufficient"]
    assert summary.loc[1, "Rated_Count"] == 1
    assert not summary.loc[1, "Rating_Sample_Sufficient"]
    assert pd.isna(summary.loc[1, "Rated_Mean_Aggregate_Rating"])
    assert summary.loc[-1, "Rated_Count"] == 0
    assert not summary.loc[-1, "Rating_Sample_Sufficient"]


def test_minimum_sample_must_be_positive():
    with pytest.raises(ValueError, match="at least one"):
        insights.cluster_rating_summary(pd.DataFrame(), minimum_sample=0)


def test_city_and_cluster_size_counts():
    frame = pd.DataFrame(
        {
            "Restaurant ID": [1, 2, 3, 4],
            "City": ["A", "A", "B", "B"],
            "Locality": ["L1", "L2", "L1", "L1"],
            "Country Code": [1, 1, 2, 2],
            "Latitude": [10.0, 10.1, 20.0, 20.1],
            "Longitude": [30.0, 30.1, 40.0, 40.1],
            "Cluster_Label": [0, 1, -1, 1],
        }
    )
    cities = insights.city_counts(frame).set_index("City")
    assert cities.loc["A", "Restaurant_Count"] == 2
    assert cities.loc["A", "Cluster_Count"] == 2
    assert cities.loc["B", "Noise_Count"] == 1
    summary = insights.cluster_summary(frame).set_index("Cluster_Label")
    assert summary.loc[-1, "Restaurant_Count"] == 1
    assert summary.loc[0, "Restaurant_Count"] == 1
    assert summary.loc[1, "Restaurant_Count"] == 2


def test_multiple_cluster_location_excludes_noise():
    distribution = pd.DataFrame(
        {
            "City": ["A", "A", "A", "B"],
            "Cluster_Label": [0, 1, -1, 2],
            "Restaurant_Count": [3, 4, 5, 2],
        }
    )
    result = insights.multi_cluster_locations(distribution, ["City"])
    assert result["City"].tolist() == ["A"]
    assert result.iloc[0]["Non_Noise_Cluster_Count"] == 2
    assert result.iloc[0]["Restaurant_Count"] == 7


def test_noise_distribution():
    frame = pd.DataFrame(
        {
            "Restaurant ID": [1, 2, 3],
            "City": ["A", "A", "B"],
            "Cluster_Label": [-1, -1, 0],
        }
    )
    noise = insights.noise_distribution(frame, "City")
    assert noise.to_dict(orient="records") == [
        {"City": "A", "Noise_Restaurant_Count": 2}
    ]


def test_country_distribution_accounts_for_all_rows():
    clusters, _ = insights.load_insights_data()
    distribution = insights.country_cluster_distribution(clusters)
    assert distribution["Restaurant_Count"].sum() == len(clusters)
    non_noise_codes = set(
        distribution.loc[distribution["Cluster_Label"].ne(-1), "Country Code"]
    )
    assert non_noise_codes == {1}
    noise_code_1 = distribution.loc[
        distribution["Cluster_Label"].eq(-1)
        & distribution["Country Code"].eq(1),
        "Restaurant_Count",
    ].sum()
    assert int(noise_code_1) == 939


def test_generated_tables_and_charts_exist():
    assert insights.TABLES_DIR.is_dir()
    assert insights.GRAPHS_DIR.is_dir()
    for filename in (
        "city_counts.csv",
        "cluster_summary.csv",
        "cluster_rating_summary.csv",
        "city_cluster_distribution.csv",
        "locality_cluster_distribution.csv",
        "country_cluster_distribution.csv",
        "cities_across_clusters.csv",
        "localities_across_clusters.csv",
        "noise_by_city.csv",
        "noise_by_country_code.csv",
    ):
        output = insights.TABLES_DIR / filename
        assert output.is_file()
        assert output.stat().st_size > 0
    for filename in (
        "insights_top_cities.png",
        "insights_cluster_sizes.png",
        "insights_cluster_ratings.png",
        "insights_noise_by_city.png",
    ):
        output = insights.GRAPHS_DIR / filename
        assert output.is_file()
        assert output.stat().st_size > 0
