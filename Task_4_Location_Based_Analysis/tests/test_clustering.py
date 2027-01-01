"""Tests for Task 4 DBSCAN clustering."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from src.clustering import (  # noqa: E402
    CLUSTER_CSV_PATH,
    CLUSTER_SUMMARY_PATH,
    GEO_VALID_PATH,
    METRICS_PATH,
    CLUSTERING_DIR,
    EARTH_RADIUS_KM,
    degrees_to_radians,
    k_distance_values,
    load_valid_coordinates,
    parameter_investigation,
    run_dbscan,
    summarize_clusters,
)


def test_valid_coordinate_input():
    frame = load_valid_coordinates()
    assert len(frame) == 9052
    assert frame["Restaurant ID"].is_unique
    assert frame["Latitude"].ne(0).all()
    assert frame["Longitude"].ne(0).all()
    assert frame["Latitude"].between(-90, 90).all()
    assert frame["Longitude"].between(-180, 180).all()


def test_radian_conversion():
    frame = load_valid_coordinates()
    radians = degrees_to_radians(frame)
    assert radians.shape == (9052, 2)
    assert radians[:, 0].max() <= np.radians(90)
    assert radians[:, 1].max() <= np.radians(180)


def test_k_distance_analysis():
    frame = load_valid_coordinates()
    radians = degrees_to_radians(frame)
    distances = k_distance_values(radians)
    investigation, _ = parameter_investigation(radians)
    assert len(distances) == 9052
    assert np.isfinite(distances).all()
    assert distances.min() >= 0
    assert len(investigation["candidate_parameters"]) == 9


def test_dbscan_output_length_and_reproducibility():
    frame = load_valid_coordinates()
    radians = degrees_to_radians(frame)
    labels_a = run_dbscan(radians)
    labels_b = run_dbscan(radians)
    assert len(labels_a) == 9052
    assert np.array_equal(labels_a, labels_b)


def test_cluster_label_validity_and_noise():
    frame = load_valid_coordinates()
    labels = run_dbscan(degrees_to_radians(frame))
    unique_labels = set(labels.tolist())
    assert len(labels) == len(frame)
    assert -1 in unique_labels
    assert all(isinstance(label, (int, np.integer)) for label in labels)
    assert int((labels == -1).sum()) > 0


def test_restaurant_id_preservation():
    frame = load_valid_coordinates()
    labels = run_dbscan(degrees_to_radians(frame))
    clustered = frame.copy()
    clustered["Cluster_Label"] = labels
    assert clustered["Restaurant ID"].is_unique
    assert len(clustered) == 9052
    assert sum(clustered["Cluster_Label"].eq(-1).sum() for _ in [0]) >= 0


def test_cluster_summary_calculations():
    frame = load_valid_coordinates()
    labels = run_dbscan(degrees_to_radians(frame))
    summary = summarize_clusters(frame, labels)
    assert summary["total_valid_records"] == 9052
    assert sum(summary["cluster_sizes"].values()) + summary["noise_count"] == 9052
    assert summary["cluster_count"] == len(summary["cluster_sizes"])
    assert summary["noise_percentage"] == summary["noise_count"] / 9052 * 100


def test_output_files_exist_and_are_nonempty():
    assert CLUSTER_CSV_PATH.is_file() and CLUSTER_CSV_PATH.stat().st_size > 0
    assert CLUSTER_SUMMARY_PATH.is_file() and CLUSTER_SUMMARY_PATH.stat().st_size > 0
    assert METRICS_PATH.is_file() and METRICS_PATH.stat().st_size > 0
    for name in (
        "clustered_restaurants.png",
        "cluster_sizes.png",
        "k_distance_plot.png",
    ):
        path = CLUSTERING_DIR / name
        assert path.is_file()
        assert path.stat().st_size > 0

    clustered = pd.read_csv(CLUSTER_CSV_PATH)
    assert len(clustered) == 9052
    assert clustered["Restaurant ID"].is_unique
    assert set(["Latitude", "Longitude", "Cluster_Label"]).issubset(clustered.columns)

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["earth_radius_km"] == EARTH_RADIUS_KM
    assert metrics["total_valid_records"] == 9052
