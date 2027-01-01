"""Haversine DBSCAN clustering for valid Task 4 coordinates."""

from __future__ import annotations

import json
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
GEO_VALID_PATH = PROJECT_DIR / "data" / "processed" / "restaurants_geo_valid.csv"
CLUSTER_CSV_PATH = PROJECT_DIR / "data" / "processed" / "restaurant_clusters.csv"
CLUSTERING_DIR = PROJECT_DIR / "outputs" / "clustering"
CLUSTER_SUMMARY_PATH = CLUSTERING_DIR / "cluster_summary.csv"
METRICS_PATH = CLUSTERING_DIR / "clustering_metrics.json"

EARTH_RADIUS_KM = 6371.0088
SELECTED_EPS_KM = 1.0
SELECTED_MIN_SAMPLES = 20

REQUIRED_COLUMNS = (
    "Restaurant ID",
    "Restaurant Name",
    "Country Code",
    "City",
    "Locality",
    "Latitude",
    "Longitude",
)


def load_valid_coordinates(path: Path | str = GEO_VALID_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Missing required clustering columns: {', '.join(missing)}")
    if len(frame) != 9052:
        raise ValueError(f"Expected 9052 valid-coordinate records, found {len(frame)}.")
    if not frame["Restaurant ID"].is_unique:
        raise ValueError("Restaurant IDs must be unique.")

    latitude = pd.to_numeric(frame["Latitude"], errors="coerce")
    longitude = pd.to_numeric(frame["Longitude"], errors="coerce")
    valid = (
        latitude.notna()
        & longitude.notna()
        & latitude.between(-90, 90)
        & longitude.between(-180, 180)
        & latitude.ne(0)
        & longitude.ne(0)
    )
    if not valid.all():
        raise ValueError("The clustering input contains missing, invalid or zero coordinates.")
    if len(frame.loc[valid]) != 9052:
        raise ValueError("Strict coordinate filtering changed the 9052-record input.")

    return frame.copy()


def degrees_to_radians(frame: pd.DataFrame) -> np.ndarray:
    coordinates = frame[["Latitude", "Longitude"]].to_numpy(dtype=float)
    if not np.isfinite(coordinates).all():
        raise ValueError("Coordinates must be finite numbers.")
    return np.radians(coordinates)


def run_dbscan(
    radians: np.ndarray,
    eps_km: float = SELECTED_EPS_KM,
    min_samples: int = SELECTED_MIN_SAMPLES,
) -> np.ndarray:
    if eps_km <= 0:
        raise ValueError("eps_km must be positive.")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1.")

    eps_radians = eps_km / EARTH_RADIUS_KM
    model = DBSCAN(
        eps=eps_radians,
        min_samples=min_samples,
        metric="haversine",
        algorithm="ball_tree",
    )
    labels = model.fit_predict(radians)
    if len(labels) != len(radians):
        raise RuntimeError("DBSCAN returned a label count different from the input count.")
    return labels


def k_distance_values(
    radians: np.ndarray,
    min_samples: int = SELECTED_MIN_SAMPLES,
) -> np.ndarray:
    neighbor_count = min(min_samples, len(radians))
    neighbors = NearestNeighbors(
        n_neighbors=neighbor_count,
        metric="haversine",
        algorithm="ball_tree",
    )
    distances, _ = neighbors.fit(radians).kneighbors(radians)
    return np.sort(distances[:, -1] * EARTH_RADIUS_KM)


def parameter_investigation(
    radians: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    k_distances = k_distance_values(radians)
    percentiles = {
        str(value): float(np.percentile(k_distances, value))
        for value in (25, 50, 75, 90, 95)
    }

    candidates: list[dict[str, object]] = []
    for eps_km in (0.5, 1.0, 1.5):
        for min_samples in (10, 20, 50):
            labels = run_dbscan(radians, eps_km, min_samples)
            cluster_labels = sorted(label for label in np.unique(labels) if label != -1)
            sizes = [int((labels == label).sum()) for label in cluster_labels]
            noise_count = int((labels == -1).sum())
            candidates.append(
                {
                    "eps_km": eps_km,
                    "min_samples": min_samples,
                    "cluster_count": len(cluster_labels),
                    "noise_count": noise_count,
                    "noise_percentage": float(noise_count / len(labels) * 100),
                    "largest_cluster_size": max(sizes) if sizes else 0,
                    "smallest_cluster_size": min(sizes) if sizes else 0,
                }
            )

    return {
        "k_distance_percentiles_km": percentiles,
        "candidate_parameters": candidates,
    }, k_distances


def summarize_clusters(frame: pd.DataFrame, labels: np.ndarray) -> dict[str, object]:
    if len(frame) != len(labels):
        raise ValueError("Frame and cluster label lengths differ.")

    cluster_labels = sorted(label for label in np.unique(labels) if label != -1)
    noise_count = int((labels == -1).sum())
    cluster_sizes = {
        str(int(label)): int((labels == label).sum())
        for label in cluster_labels
    }

    cluster_frame = frame.assign(Cluster_Label=labels)
    non_noise = cluster_frame.loc[cluster_frame["Cluster_Label"] != -1].copy()

    city_distribution = (
        non_noise.groupby(["Cluster_Label", "City"], as_index=False)
        .size()
        .rename(columns={"size": "Restaurant_Count"})
        .sort_values(["Cluster_Label", "Restaurant_Count", "City"], ascending=[True, False, True])
    )
    country_distribution = (
        non_noise.groupby(["Cluster_Label", "Country Code"], as_index=False)
        .size()
        .rename(columns={"size": "Restaurant_Count"})
        .sort_values(["Cluster_Label", "Restaurant_Count", "Country Code"], ascending=[True, False, True])
    )

    sizes = list(cluster_sizes.values())
    return {
        "total_valid_records": int(len(frame)),
        "cluster_count": len(cluster_labels),
        "noise_count": noise_count,
        "noise_percentage": float(noise_count / len(frame) * 100),
        "largest_cluster_size": max(sizes) if sizes else 0,
        "smallest_non_noise_cluster_size": min(sizes) if sizes else 0,
        "cluster_sizes": cluster_sizes,
        "city_distribution": city_distribution,
        "country_distribution": country_distribution,
    }


def create_clustered_restaurant_csv(
    frame: pd.DataFrame,
    labels: np.ndarray,
) -> pd.DataFrame:
    output = frame[
        [
            "Restaurant ID",
            "Restaurant Name",
            "Country Code",
            "City",
            "Locality",
            "Latitude",
            "Longitude",
        ]
    ].copy()
    output["Cluster_Label"] = labels
    if len(output) != 9052:
        raise RuntimeError("Clustered restaurant output must contain 9052 records.")
    if not output["Restaurant ID"].is_unique:
        raise RuntimeError("Restaurant IDs must remain unique.")
    if set(output["Cluster_Label"].unique()).intersection({-1}) or labels.size:
        for label in output["Cluster_Label"].unique():
            if not isinstance(label, (int, np.integer)):
                raise RuntimeError("Cluster labels must be integers.")
    return output


def save_cluster_outputs(
    frame: pd.DataFrame,
    labels: np.ndarray,
    investigation: dict[str, object],
    k_distances: np.ndarray,
) -> dict[str, object]:
    CLUSTERING_DIR.mkdir(parents=True, exist_ok=True)
    summary = summarize_clusters(frame, labels)

    clustered = create_clustered_restaurant_csv(frame, labels)
    clustered.to_csv(CLUSTER_CSV_PATH, index=False)

    rows = [
        {
            "Cluster_Label": int(label),
            "Restaurant_Count": int(size),
        }
        for label, size in summary["cluster_sizes"].items()
    ]
    rows.append(
        {
            "Cluster_Label": -1,
            "Restaurant_Count": summary["noise_count"],
        }
    )
    cluster_summary = pd.DataFrame(rows)
    cluster_summary.to_csv(CLUSTER_SUMMARY_PATH, index=False)

    metrics = {
        "earth_radius_km": EARTH_RADIUS_KM,
        "distance_metric": "haversine",
        "coordinate_unit": "latitude/longitude in radians",
        "selected_eps_km": SELECTED_EPS_KM,
        "selected_eps_radians": SELECTED_EPS_KM / EARTH_RADIUS_KM,
        "selected_min_samples": SELECTED_MIN_SAMPLES,
        "parameter_selection": (
            "eps=1.0 km is close to the 75th percentile of the 20-neighbor "
            "k-distance (1.026 km) and distinguishes dense local regions "
            "without the broader 1.5 km setting. min_samples=20 requires 20 "
            "nearby restaurants to support a dense region."
        ),
        "k_distance_analysis": investigation,
        "total_valid_records": summary["total_valid_records"],
        "cluster_count": summary["cluster_count"],
        "noise_count": summary["noise_count"],
        "noise_percentage": summary["noise_percentage"],
        "largest_cluster_size": summary["largest_cluster_size"],
        "smallest_non_noise_cluster_size": summary["smallest_non_noise_cluster_size"],
        "cluster_sizes": summary["cluster_sizes"],
        "cluster_city_distribution": summary["city_distribution"].to_dict(orient="records"),
        "cluster_country_distribution": summary["country_distribution"].to_dict(orient="records"),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    create_cluster_visualizations(frame, labels, k_distances)
    return summary


def create_cluster_visualizations(
    frame: pd.DataFrame,
    labels: np.ndarray,
    k_distances: np.ndarray,
) -> None:
    clustered = frame.assign(Cluster_Label=labels)
    noise = clustered["Cluster_Label"] == -1

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(
        clustered.loc[noise, "Longitude"],
        clustered.loc[noise, "Latitude"],
        s=8,
        alpha=0.25,
        color="0.65",
        label="Noise",
    )
    for label in sorted(set(labels) - {-1}):
        subset = clustered["Cluster_Label"] == label
        ax.scatter(
            clustered.loc[subset, "Longitude"],
            clustered.loc[subset, "Latitude"],
            s=12,
            alpha=0.65,
            label=f"Cluster {int(label)}",
        )
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_title("DBSCAN Geographic Clusters (Haversine Distance)")
    ax.set_xlabel("Longitude (degrees)")
    ax.set_ylabel("Latitude (degrees)")
    ax.legend(markerscale=2, ncol=3, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(CLUSTERING_DIR / "clustered_restaurants.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = summarize_clusters(frame, labels)
    sizes = summary["cluster_sizes"]
    fig, ax = plt.subplots(figsize=(12, 7))
    labels_sorted = sorted(sizes, key=lambda value: sizes[value], reverse=True)
    values = [sizes[label] for label in labels_sorted]
    ax.bar([str(label) for label in labels_sorted], values, color="#4c78a8")
    ax.set_title("DBSCAN Cluster Sizes")
    ax.set_xlabel("Cluster Label")
    ax.set_ylabel("Restaurant Count")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(CLUSTERING_DIR / "cluster_sizes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(np.arange(1, len(k_distances) + 1), k_distances, linewidth=0.8)
    ax.axhline(SELECTED_EPS_KM, color="crimson", linestyle="--", label=f"{SELECTED_EPS_KM:.1f} km selected eps")
    ax.set_title("20-Neighbor Haversine k-Distance Plot")
    ax.set_xlabel("Restaurants sorted by k-distance")
    ax.set_ylabel("20th-neighbor distance (km)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CLUSTERING_DIR / "k_distance_plot.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_clustering() -> dict[str, object]:
    frame = load_valid_coordinates()
    radians = degrees_to_radians(frame)
    investigation, k_distances = parameter_investigation(radians)
    labels = run_dbscan(radians)
    summary = save_cluster_outputs(frame, labels, investigation, k_distances)

    account_check = (
        len(labels)
        == summary["total_valid_records"]
        == len(frame)
        == 9052
    )
    if not account_check:
        raise RuntimeError("DBSCAN result did not account for all 9052 valid records.")
    cluster_total = sum(summary["cluster_sizes"].values()) + summary["noise_count"]
    if cluster_total != 9052:
        raise RuntimeError("Cluster counts plus noise do not equal 9052.")

    return summary


if __name__ == "__main__":
    print(json.dumps(run_clustering(), indent=2, default=str))
