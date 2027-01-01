"""Interpret approved Task 5 DBSCAN results without changing cluster labels."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
CLUSTERS_PATH = PROCESSED_DIR / "restaurant_clusters.csv"
GEO_VALID_PATH = PROCESSED_DIR / "restaurants_geo_valid.csv"
RATED_PATH = PROCESSED_DIR / "restaurants_rated.csv"
METRICS_PATH = PROJECT_DIR / "outputs" / "clustering" / "clustering_metrics.json"
TABLES_DIR = PROJECT_DIR / "outputs" / "tables"
GRAPHS_DIR = PROJECT_DIR / "outputs" / "graphs"
REPORT_PATH = PROJECT_DIR / "reports" / "geographic_insights.md"

RATING_MINIMUM_SAMPLE = 30
SPARSE_CLUSTER_MAX_SIZE = 100

REQUIRED_CLUSTER_COLUMNS = {
    "Restaurant ID",
    "Restaurant Name",
    "Country Code",
    "City",
    "Locality",
    "Latitude",
    "Longitude",
    "Cluster_Label",
}


def load_insights_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    clusters = pd.read_csv(CLUSTERS_PATH)
    geographic = pd.read_csv(GEO_VALID_PATH)
    rated = pd.read_csv(RATED_PATH)

    missing = sorted(REQUIRED_CLUSTER_COLUMNS.difference(clusters.columns))
    if missing:
        raise ValueError(f"Clustering output is missing columns: {', '.join(missing)}")
    if len(clusters) != 9052 or len(geographic) != 9052:
        raise ValueError("Expected 9,052 rows in both geographic and clustering datasets.")
    if not clusters["Restaurant ID"].is_unique:
        raise ValueError("Restaurant IDs are not unique in Stage 5 clustering output.")
    if not geographic["Restaurant ID"].is_unique:
        raise ValueError("Restaurant IDs are not unique in geographic dataset.")
    if set(clusters["Restaurant ID"]) != set(geographic["Restaurant ID"]):
        raise ValueError("Stage 5 clustering IDs do not match the geographic dataset.")

    validation = clusters[["Restaurant ID", "Latitude", "Longitude"]].merge(
        geographic[["Restaurant ID", "Latitude", "Longitude"]],
        on="Restaurant ID",
        how="outer",
        suffixes=("_cluster", "_geographic"),
        validate="one_to_one",
        indicator=True,
    )
    coordinates_match = (
        validation["_merge"].eq("both")
        & validation["Latitude_cluster"].eq(validation["Latitude_geographic"])
        & validation["Longitude_cluster"].eq(validation["Longitude_geographic"])
    )
    if not coordinates_match.all():
        raise ValueError("Stage 5 coordinates differ from the approved geographic dataset.")

    if clusters["Cluster_Label"].isna().any():
        raise ValueError("Stage 5 clustering output contains missing labels.")
    if (clusters["Cluster_Label"] < -1).any():
        raise ValueError("Unexpected cluster label below DBSCAN noise label -1.")
    if (
        clusters["Latitude"].eq(0).any()
        or clusters["Longitude"].eq(0).any()
        or not clusters["Latitude"].between(-90, 90).all()
        or not clusters["Longitude"].between(-180, 180).all()
    ):
        raise ValueError("Stage 5 clustering output contains invalid coordinates.")
    if not rated["Restaurant ID"].is_unique:
        raise ValueError("Rated dataset contains duplicate Restaurant IDs.")
    if not rated["Aggregate rating"].gt(0).all():
        raise ValueError("Rated dataset contains unrated records.")

    rating_columns = rated[["Restaurant ID", "Aggregate rating"]].copy()
    insights = clusters.merge(
        rating_columns,
        on="Restaurant ID",
        how="left",
        validate="one_to_one",
    )
    insights["Rating_Available"] = insights["Aggregate rating"].notna()
    return clusters.copy(), insights


def city_counts(clusters: pd.DataFrame) -> pd.DataFrame:
    return (
        clusters.groupby("City", as_index=False)
        .agg(
            Restaurant_Count=("Restaurant ID", "count"),
            Cluster_Count=("Cluster_Label", lambda labels: labels[labels.ne(-1)].nunique()),
            Noise_Count=("Cluster_Label", lambda labels: labels.eq(-1).sum()),
        )
        .sort_values(["Restaurant_Count", "City"], ascending=[False, True])
        .reset_index(drop=True)
    )


def cluster_summary(clusters: pd.DataFrame) -> pd.DataFrame:
    summary = (
        clusters.groupby("Cluster_Label", as_index=False)
        .agg(
            Restaurant_Count=("Restaurant ID", "count"),
            City_Count=("City", "nunique"),
            Locality_Count=("Locality", "nunique"),
            Country_Code_Count=("Country Code", "nunique"),
            Latitude_Min=("Latitude", "min"),
            Latitude_Max=("Latitude", "max"),
            Longitude_Min=("Longitude", "min"),
            Longitude_Max=("Longitude", "max"),
        )
    )
    summary["Is_Noise"] = summary["Cluster_Label"].eq(-1)
    summary["Sparse_By_Count"] = (
        summary["Cluster_Label"].ne(-1)
        & summary["Restaurant_Count"].lt(SPARSE_CLUSTER_MAX_SIZE)
    )
    summary["Latitude_Span_Degrees"] = summary["Latitude_Max"] - summary["Latitude_Min"]
    summary["Longitude_Span_Degrees"] = summary["Longitude_Max"] - summary["Longitude_Min"]
    return summary.sort_values(
        ["Is_Noise", "Restaurant_Count", "Cluster_Label"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def cluster_rating_summary(
    insights: pd.DataFrame,
    minimum_sample: int = RATING_MINIMUM_SAMPLE,
) -> pd.DataFrame:
    if minimum_sample < 1:
        raise ValueError("minimum_sample must be at least one.")

    rows: list[dict[str, object]] = []
    for label, group in insights.groupby("Cluster_Label", sort=True):
        rated_values = group.loc[
            group["Aggregate rating"].notna() & group["Aggregate rating"].gt(0),
            "Aggregate rating",
        ]
        rated_count = int(rated_values.count())
        total_count = int(len(group))
        sufficient = rated_count >= minimum_sample
        rows.append(
            {
                "Cluster_Label": int(label),
                "Is_Noise": int(label) == -1,
                "Restaurant_Count": total_count,
                "Rated_Count": rated_count,
                "Unrated_Count": total_count - rated_count,
                "Rating_Availability_Percent": rated_count / total_count * 100,
                "Rated_Mean_Aggregate_Rating": (
                    float(rated_values.mean()) if sufficient else float("nan")
                ),
                "Minimum_Rated_Sample": minimum_sample,
                "Rating_Sample_Sufficient": sufficient,
            }
        )
    return pd.DataFrame(rows)


def city_cluster_distribution(clusters: pd.DataFrame) -> pd.DataFrame:
    return (
        clusters.groupby(["City", "Cluster_Label"], as_index=False)
        .agg(Restaurant_Count=("Restaurant ID", "count"))
        .sort_values(["City", "Restaurant_Count", "Cluster_Label"], ascending=[True, False, True])
        .reset_index(drop=True)
    )


def locality_cluster_distribution(clusters: pd.DataFrame) -> pd.DataFrame:
    return (
        clusters.groupby(["City", "Locality", "Cluster_Label"], as_index=False)
        .agg(Restaurant_Count=("Restaurant ID", "count"))
        .sort_values(
            ["City", "Locality", "Restaurant_Count", "Cluster_Label"],
            ascending=[True, True, False, True],
        )
        .reset_index(drop=True)
    )


def multi_cluster_locations(
    distribution: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    non_noise = distribution.loc[distribution["Cluster_Label"].ne(-1)]
    return (
        non_noise.groupby(group_columns, as_index=False)
        .agg(
            Non_Noise_Cluster_Count=("Cluster_Label", "nunique"),
            Restaurant_Count=("Restaurant_Count", "sum"),
        )
        .loc[lambda frame: frame["Non_Noise_Cluster_Count"].gt(1)]
        .sort_values(
            ["Non_Noise_Cluster_Count", "Restaurant_Count"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )


def noise_distribution(clusters: pd.DataFrame, group_column: str) -> pd.DataFrame:
    noise = clusters.loc[clusters["Cluster_Label"].eq(-1)]
    return (
        noise.groupby(group_column, as_index=False)
        .agg(Noise_Restaurant_Count=("Restaurant ID", "count"))
        .sort_values(["Noise_Restaurant_Count", group_column], ascending=[False, True])
        .reset_index(drop=True)
    )


def country_cluster_distribution(clusters: pd.DataFrame) -> pd.DataFrame:
    return (
        clusters.groupby(["Country Code", "Cluster_Label"], as_index=False)
        .agg(Restaurant_Count=("Restaurant ID", "count"))
        .sort_values(
            ["Country Code", "Restaurant_Count", "Cluster_Label"],
            ascending=[True, False, True],
        )
        .reset_index(drop=True)
    )


def write_tables(results: dict[str, pd.DataFrame]) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for filename, frame in results.items():
        frame.to_csv(TABLES_DIR / filename, index=False)


def create_insight_charts(
    cities: pd.DataFrame,
    clusters: pd.DataFrame,
    ratings: pd.DataFrame,
    noise_cities: pd.DataFrame,
) -> list[Path]:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    paths: list[Path] = []

    city_chart = cities.head(15).copy()
    city_chart["City"] = city_chart["City"].astype(str).str.replace(
        "\ufffd", "[U+FFFD]", regex=False
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(
        data=city_chart,
        x="Restaurant_Count",
        y="City",
        color="#4c78a8",
        ax=ax,
    )
    ax.set_title("Cities with the Largest Restaurant Counts")
    ax.set_xlabel("Restaurant Count")
    ax.set_ylabel("City")
    path = GRAPHS_DIR / "insights_top_cities.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    non_noise = clusters.loc[clusters["Cluster_Label"].ne(-1)].sort_values(
        "Restaurant_Count", ascending=False
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(
        data=non_noise,
        x="Restaurant_Count",
        y="Cluster_Label",
        color="#59a14f",
        ax=ax,
    )
    ax.set_title("Restaurant Counts by DBSCAN Cluster (Noise Excluded)")
    ax.set_xlabel("Restaurant Count")
    ax.set_ylabel("DBSCAN Cluster Label")
    path = GRAPHS_DIR / "insights_cluster_sizes.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    eligible = ratings.loc[
        ratings["Rating_Sample_Sufficient"] & ratings["Cluster_Label"].ne(-1)
    ].sort_values("Rated_Mean_Aggregate_Rating", ascending=False)
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.barplot(
        data=eligible,
        x="Rated_Mean_Aggregate_Rating",
        y="Cluster_Label",
        color="#f28e2b",
        ax=ax,
    )
    ax.set_xlim(0, 5)
    ax.set_title(
        f"Mean Aggregate Rating by Cluster (At Least {RATING_MINIMUM_SAMPLE} Rated Records)"
    )
    ax.set_xlabel("Mean Aggregate Rating (rated restaurants only)")
    ax.set_ylabel("DBSCAN Cluster Label")
    for patch, (_, row) in zip(ax.patches, eligible.iterrows()):
        ax.text(
            min(float(row["Rated_Mean_Aggregate_Rating"]) + 0.05, 4.85),
            patch.get_y() + patch.get_height() / 2,
            f'n={int(row["Rated_Count"])}',
            va="center",
            fontsize=8,
        )
    path = GRAPHS_DIR / "insights_cluster_ratings.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(12, 7))
    noise_chart = noise_cities.head(15).copy()
    noise_chart["City"] = noise_chart["City"].astype(str).str.replace(
        "\ufffd", "[U+FFFD]", regex=False
    )
    sns.barplot(
        data=noise_chart,
        x="Noise_Restaurant_Count",
        y="City",
        color="#9c9c9c",
        ax=ax,
    )
    ax.set_title("DBSCAN Noise Records by City (Noise Is Not an Error Label)")
    ax.set_xlabel("Noise Restaurant Count")
    ax.set_ylabel("City")
    path = GRAPHS_DIR / "insights_noise_by_city.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    paths.append(path)

    for output_path in paths:
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Insight chart was not created: {output_path}")
    return paths


def analyze() -> dict[str, pd.DataFrame]:
    clusters, insights = load_insights_data()
    cities = city_counts(clusters)
    cluster_sizes = cluster_summary(clusters)
    ratings = cluster_rating_summary(insights)
    city_distribution = city_cluster_distribution(clusters)
    locality_distribution = locality_cluster_distribution(clusters)
    country_distribution = country_cluster_distribution(clusters)
    multi_city = multi_cluster_locations(city_distribution, ["City"])
    multi_locality = multi_cluster_locations(locality_distribution, ["City", "Locality"])
    noise_cities = noise_distribution(clusters, "City")
    noise_countries = noise_distribution(clusters, "Country Code")

    results = {
        "city_counts.csv": cities,
        "cluster_summary.csv": cluster_sizes,
        "cluster_rating_summary.csv": ratings,
        "city_cluster_distribution.csv": city_distribution,
        "locality_cluster_distribution.csv": locality_distribution,
        "country_cluster_distribution.csv": country_distribution,
        "cities_across_clusters.csv": multi_city,
        "localities_across_clusters.csv": multi_locality,
        "noise_by_city.csv": noise_cities,
        "noise_by_country_code.csv": noise_countries,
    }
    write_tables(results)
    create_insight_charts(cities, cluster_sizes, ratings, noise_cities)
    return results


def main() -> None:
    results = analyze()
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "approved_stage5_cluster_count": metrics["cluster_count"],
                "stage5_noise_count": metrics["noise_count"],
                "rating_minimum_sample": RATING_MINIMUM_SAMPLE,
                "tables": {name: len(frame) for name, frame in results.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
