"""Exploratory data analysis for the Task 4 location-based analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
CLEANED_PATH = PROCESSED_DIR / "restaurants_cleaned.csv"
GEO_VALID_PATH = PROCESSED_DIR / "restaurants_geo_valid.csv"
RATED_PATH = PROCESSED_DIR / "restaurants_rated.csv"
GRAPHS_DIR = PROJECT_DIR / "outputs" / "graphs"
REPORT_PATH = PROJECT_DIR / "reports" / "eda_summary.md"

RATING_MINIMUM_SAMPLE = 20


def load_eda_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cleaned = pd.read_csv(CLEANED_PATH)
    geo_valid = pd.read_csv(GEO_VALID_PATH)
    rated = pd.read_csv(RATED_PATH)

    if cleaned.empty:
        raise ValueError("The cleaned dataset is empty.")
    if geo_valid.empty:
        raise ValueError("The geographic-valid dataset is empty.")
    if rated.empty:
        raise ValueError("The rated-only dataset is empty.")
    if not cleaned["Restaurant ID"].is_unique:
        raise ValueError("Restaurant ID values must be unique in the cleaned dataset.")
    if not geo_valid["Restaurant ID"].is_unique:
        raise ValueError("Restaurant ID values must be unique in the geographic dataset.")
    if not rated["Aggregate rating"].gt(0).all():
        raise ValueError("The rated-only dataset contains unrated records.")

    geo_valid = geo_valid.loc[
        geo_valid["Latitude"].between(-90, 90)
        & geo_valid["Longitude"].between(-180, 180)
        & geo_valid["Latitude"].ne(0)
        & geo_valid["Longitude"].ne(0)
    ].copy()

    return cleaned, geo_valid, rated


def country_distribution(cleaned: pd.DataFrame) -> pd.DataFrame:
    return (
        cleaned.groupby("Country Code", as_index=False)
        .agg(Restaurant_Count=("Restaurant ID", "count"))
        .sort_values(["Restaurant_Count", "Country Code"], ascending=[False, True])
        .reset_index(drop=True)
    )


def top_cities(cleaned: pd.DataFrame, limit: int = 15) -> pd.DataFrame:
    result = (
        cleaned.groupby("City", as_index=False)
        .agg(Restaurant_Count=("Restaurant ID", "count"))
        .sort_values(["Restaurant_Count", "City"], ascending=[False, True])
        .head(limit)
        .reset_index(drop=True)
    )
    return result


def top_localities(cleaned: pd.DataFrame, limit: int = 15) -> pd.DataFrame:
    result = (
        cleaned.groupby(["Locality", "City"], as_index=False)
        .agg(Restaurant_Count=("Restaurant ID", "count"))
        .sort_values(["Restaurant_Count", "Locality", "City"], ascending=[False, True, True])
        .head(limit)
        .reset_index(drop=True)
    )
    return result


def location_rating_summary(
    rated: pd.DataFrame,
    location_column: str,
    minimum_sample: int = RATING_MINIMUM_SAMPLE,
) -> pd.DataFrame:
    if location_column not in rated.columns:
        raise KeyError(f"Unknown location column: {location_column}")

    result = (
        rated.groupby(location_column, as_index=False)
        .agg(
            Average_Rating=("Aggregate rating", "mean"),
            Sample_Count=("Restaurant ID", "count"),
        )
        .loc[lambda frame: frame["Sample_Count"].ge(minimum_sample)]
        .sort_values(["Average_Rating", location_column], ascending=[False, True])
        .reset_index(drop=True)
    )
    return result


def city_average_ratings(
    rated: pd.DataFrame,
    minimum_sample: int = RATING_MINIMUM_SAMPLE,
) -> pd.DataFrame:
    return location_rating_summary(rated, "City", minimum_sample)


def locality_average_ratings(
    rated: pd.DataFrame,
    minimum_sample: int = RATING_MINIMUM_SAMPLE,
) -> pd.DataFrame:
    return location_rating_summary(rated, "Locality", minimum_sample)


def currency_cost_summary(cleaned: pd.DataFrame) -> pd.DataFrame:
    return (
        cleaned.groupby("Currency", as_index=False)
        .agg(
            Restaurant_Count=("Restaurant ID", "count"),
            Average_Cost=("Average Cost for two", "mean"),
            Median_Cost=("Average Cost for two", "median"),
        )
        .sort_values("Currency")
        .reset_index(drop=True)
    )


def service_availability_by_city(cleaned: pd.DataFrame, limit: int = 15) -> pd.DataFrame:
    required = {
        "City",
        "Has Table booking",
        "Has Online delivery",
        "Is delivering now",
    }
    missing = sorted(required.difference(cleaned.columns))
    if missing:
        raise KeyError(f"Missing service columns: {', '.join(missing)}")

    top_city_names = top_cities(cleaned, limit)["City"]
    frame = cleaned.loc[cleaned["City"].isin(top_city_names)].copy()
    for column in ["Has Table booking", "Has Online delivery", "Is delivering now"]:
        frame[column] = frame[column].astype(str).str.strip().str.casefold().eq("yes")

    return (
        frame.groupby("City", as_index=False)
        .agg(
            Restaurant_Count=("Restaurant ID", "count"),
            Table_Booking_Percent=("Has Table booking", lambda values: 100 * values.mean()),
            Online_Delivery_Percent=("Has Online delivery", lambda values: 100 * values.mean()),
            Delivering_Now_Percent=("Is delivering now", lambda values: 100 * values.mean()),
        )
        .sort_values("Restaurant_Count", ascending=False)
        .reset_index(drop=True)
    )


def save_graph(graph_filename: str, graph_callback) -> Path:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    graph_callback()
    graph_path = GRAPHS_DIR / graph_filename
    plt.savefig(graph_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    if not graph_path.is_file() or graph_path.stat().st_size == 0:
        raise RuntimeError(f"Graph was not created: {graph_path}")
    return graph_path


def create_visualizations(
    cleaned: pd.DataFrame,
    geo_valid: pd.DataFrame,
    rated: pd.DataFrame,
) -> dict[str, Path]:
    sns.set_theme(style="whitegrid")
    country = country_distribution(cleaned)
    cities = top_cities(cleaned)
    localities = top_localities(cleaned)
    city_ratings = city_average_ratings(rated)
    locality_ratings = locality_average_ratings(rated)
    currencies = currency_cost_summary(cleaned)

    def country_plot():
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.barplot(data=country, x="Restaurant_Count", y="Country Code", orient="h", ax=ax)
        ax.set_title("Restaurant Distribution by Country Code")
        ax.set_xlabel("Restaurant Count")
        ax.set_ylabel("Country Code")

    def city_plot():
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.barplot(data=cities, x="Restaurant_Count", y="City", orient="h", ax=ax)
        ax.set_title("Top 15 Cities by Restaurant Count")
        ax.set_xlabel("Restaurant Count")
        ax.set_ylabel("City")

    def locality_plot():
        frame = localities.copy()
        frame["Location"] = frame["Locality"] + ", " + frame["City"]
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.barplot(data=frame, x="Restaurant_Count", y="Location", orient="h", ax=ax)
        ax.set_title("Top 15 Localities by Restaurant Count")
        ax.set_xlabel("Restaurant Count")
        ax.set_ylabel("Locality, City")

    def scatter_plot():
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.scatter(
            geo_valid["Longitude"],
            geo_valid["Latitude"],
            s=8,
            alpha=0.25,
            color="#1f77b4",
        )
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_title("Restaurant Geographic Scatter (Strictly Valid Coordinates)")
        ax.set_xlabel("Longitude (degrees)")
        ax.set_ylabel("Latitude (degrees)")

    def latitude_plot():
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.histplot(geo_valid["Latitude"], bins=40, kde=False, ax=ax)
        ax.set_title("Latitude Distribution for Strictly Valid Coordinates")
        ax.set_xlabel("Latitude (degrees)")
        ax.set_ylabel("Restaurant Count")

    def longitude_plot():
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.histplot(geo_valid["Longitude"], bins=40, kde=False, ax=ax)
        ax.set_title("Longitude Distribution for Strictly Valid Coordinates")
        ax.set_xlabel("Longitude (degrees)")
        ax.set_ylabel("Restaurant Count")

    def rating_plot():
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.histplot(rated["Aggregate rating"], bins=np.arange(0.5, 5.1, 0.1), kde=False, ax=ax)
        ax.set_title("Aggregate Rating Distribution (Rated Restaurants Only)")
        ax.set_xlabel("Aggregate Rating")
        ax.set_ylabel("Restaurant Count")
        ax.set_xlim(0.5, 5)

    def city_rating_plot():
        frame = city_ratings.sort_values("Average_Rating", ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.barplot(data=frame, x="Average_Rating", y="City", orient="h", ax=ax)
        ax.set_xlim(0, 5)
        ax.set_title(f"Top 15 City Average Ratings (Minimum {RATING_MINIMUM_SAMPLE} Rated Records)")
        ax.set_xlabel("Average Aggregate Rating")
        ax.set_ylabel("City")
        for patch, (_, row) in zip(ax.patches, frame.iterrows()):
            ax.text(
                min(row["Average_Rating"] + 0.08, 4.85),
                patch.get_y() + patch.get_height() / 2,
                f'n={int(row["Sample_Count"])}',
                va="center",
                fontsize=9,
            )

    def locality_rating_plot():
        frame = locality_ratings.sort_values("Average_Rating", ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(12, 9))
        sns.barplot(data=frame, x="Average_Rating", y="Locality", orient="h", ax=ax)
        ax.set_xlim(0, 5)
        ax.set_title(
            f"Top 15 Locality Average Ratings (Minimum {RATING_MINIMUM_SAMPLE} Rated Records)"
        )
        ax.set_xlabel("Average Aggregate Rating")
        ax.set_ylabel("Locality")
        for patch, (_, row) in zip(ax.patches, frame.iterrows()):
            ax.text(
                min(row["Average_Rating"] + 0.08, 4.85),
                patch.get_y() + patch.get_height() / 2,
                f'n={int(row["Sample_Count"])}',
                va="center",
                fontsize=9,
            )

    def currency_plot():
        fig_count = max(1, len(currencies))
        fig, axes = plt.subplots(
            fig_count,
            1,
            figsize=(12, max(8, fig_count * 0.9)),
            sharex=False,
        )
        if fig_count == 1:
            axes = [axes]
        for ax, (_, row) in zip(axes, currencies.iterrows()):
            display_currency = str(row["Currency"])
            if display_currency.startswith("Pounds"):
                display_currency = "Pounds"
            ax.barh([display_currency], [row["Average_Cost"]], color="#4c78a8")
            ax.set_xlabel("Average Cost for Two (native currency)")
            ax.set_ylabel("Currency")
            ax.text(
                row["Average_Cost"],
                0,
                f'n={int(row["Restaurant_Count"])}',
                va="center",
                ha="left",
                fontsize=8,
            )
        fig.suptitle("Currency-Wise Average Cost for Two (Currencies Kept Separate)", y=1.001)
        fig.tight_layout()

    def density_plot():
        fig, ax = plt.subplots(figsize=(12, 8))
        hb = ax.hexbin(
            geo_valid["Longitude"],
            geo_valid["Latitude"],
            gridsize=35,
            cmap="viridis",
            mincnt=1,
        )
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_title("Restaurant Coordinate Density (Strictly Valid Coordinates)")
        ax.set_xlabel("Longitude (degrees)")
        ax.set_ylabel("Latitude (degrees)")
        fig.colorbar(hb, ax=ax, label="Restaurant Count per Hexagon")

    callbacks = {
        "country_distribution.png": country_plot,
        "top_15_cities.png": city_plot,
        "top_15_localities.png": locality_plot,
        "geographic_scatter.png": scatter_plot,
        "latitude_distribution.png": latitude_plot,
        "longitude_distribution.png": longitude_plot,
        "rating_distribution.png": rating_plot,
        "city_average_ratings.png": city_rating_plot,
        "locality_average_ratings.png": locality_rating_plot,
        "currency_cost_analysis.png": currency_plot,
        "restaurant_density_hexbin.png": density_plot,
    }
    return {
        filename: save_graph(filename, callback)
        for filename, callback in callbacks.items()
    }


def run_eda() -> dict[str, object]:
    cleaned, geo_valid, rated = load_eda_datasets()
    results = {
        "country": country_distribution(cleaned),
        "cities": top_cities(cleaned),
        "localities": top_localities(cleaned),
        "city_ratings": city_average_ratings(rated),
        "locality_ratings": locality_average_ratings(rated),
        "currency_cost": currency_cost_summary(cleaned),
        "service_availability": service_availability_by_city(cleaned),
    }
    results["graphs"] = create_visualizations(cleaned, geo_valid, rated)
    return results


if __name__ == "__main__":
    run_eda()
