"""Content-based restaurant recommendation using staged feature artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.feature_engineering import build_feature_representations
from src.preprocessing import normalize_text, split_cuisines, validate_price_range


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "restaurants_processed.csv"
DEFAULT_CUISINE_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "cuisine_features.csv"
DEFAULT_FEATURE_WEIGHTS = {
    "cuisines": 0.70,
    "price_range": 0.15,
    "city": 0.075,
    "locality": 0.075,
}
DISPLAY_COLUMNS = (
    "Restaurant ID",
    "Restaurant Name",
    "Cuisines",
    "City",
    "Locality",
    "Price range",
    "Aggregate rating",
    "Average Cost for two",
    "Currency",
    "Has Table booking",
    "Has Online delivery",
    "Similarity",
)


@dataclass(frozen=True)
class RecommendationResult:
    """Recommendations and an explicit no-results message, if applicable."""

    recommendations: pd.DataFrame
    message: str | None = None


def load_recommendation_data(
    processed_path: str | Path | None = None,
    cuisine_features_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed restaurant data and its cuisine feature matrix."""
    data_path = Path(processed_path) if processed_path else DEFAULT_PROCESSED_PATH
    features_path = (
        Path(cuisine_features_path)
        if cuisine_features_path
        else DEFAULT_CUISINE_FEATURES_PATH
    )
    restaurants = pd.read_csv(data_path)
    cuisine_features = pd.read_csv(features_path)

    required_data = {
        "Restaurant ID",
        "Restaurant Name",
        "Cuisine tokens",
        "City normalized",
        "Locality normalized",
        "Price range",
        "Has Table booking",
        "Has Online delivery",
        "Aggregate rating",
    }
    missing = sorted(required_data.difference(restaurants.columns))
    if missing:
        raise ValueError(f"Processed restaurant data is missing columns: {missing}")
    if "Restaurant ID" not in cuisine_features.columns:
        raise ValueError("Cuisine feature data must include Restaurant ID as a join key")
    if not restaurants["Restaurant ID"].equals(cuisine_features["Restaurant ID"]):
        raise ValueError(
            "Restaurant IDs are not aligned in order between the processed data "
            "and cuisine features"
        )
    return restaurants, cuisine_features


def _normalize_cuisine_preferences(
    preference: str | Sequence[str] | None,
) -> list[str]:
    if preference is None:
        return []
    values = [preference] if isinstance(preference, str) else list(preference)
    tokens: list[str] = []
    for value in values:
        for token in split_cuisines(value):
            if token not in tokens:
                tokens.append(token)
    return tokens


def _normalize_service_preference(value: object, field_name: str) -> str | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, bool):
        return "Yes" if value else "No"
    normalized = normalize_text(value)
    if normalized in {"yes", "y", "true", "1"}:
        return "Yes"
    if normalized in {"no", "n", "false", "0"}:
        return "No"
    raise ValueError(f"{field_name} preference must be Yes or No")


def _validate_feature_weights(weights: dict[str, float] | None) -> dict[str, float]:
    configured = dict(DEFAULT_FEATURE_WEIGHTS if weights is None else weights)
    unknown = set(configured).difference(DEFAULT_FEATURE_WEIGHTS)
    if unknown:
        raise ValueError(f"Unknown feature weight(s): {sorted(unknown)}")
    for name, value in configured.items():
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Feature weight for {name} must be finite and non-negative")
    if not any(value > 0 for value in configured.values()):
        raise ValueError("At least one feature weight must be positive")
    return configured


class RecommendationEngine:
    """Filter eligible restaurants and rank them against explicit preferences.

    Similarity is a weighted mean of per-block cosine similarities. The default
    weights favor cuisine (0.70), with price range (0.15) and city/locality
    (0.075 each) as secondary content signals. Weights are starting values only,
    not optimized or empirically validated. Rating is used only as a tie-breaker.
    """

    def __init__(
        self,
        restaurants: pd.DataFrame,
        cuisine_features: pd.DataFrame,
        feature_weights: dict[str, float] | None = None,
    ) -> None:
        if "Restaurant ID" not in restaurants.columns:
            raise ValueError("Restaurant data must include Restaurant ID")
        if "Restaurant ID" not in cuisine_features.columns:
            raise ValueError("Cuisine features must include Restaurant ID as a join key")
        if not restaurants["Restaurant ID"].reset_index(drop=True).equals(
            cuisine_features["Restaurant ID"].reset_index(drop=True)
        ):
            raise ValueError(
                "Restaurant IDs are not aligned in order between the input frames"
            )

        cuisine_columns = [
            column
            for column in cuisine_features.columns
            if column != "Restaurant ID"
        ]
        if any(not column.startswith("cuisine__") for column in cuisine_columns):
            raise ValueError("Cuisine feature matrix contains non-cuisine feature columns")
        if restaurants["Restaurant ID"].isna().any():
            raise ValueError("Restaurant ID contains missing values")

        keep = ~restaurants["Restaurant ID"].duplicated(keep="first")
        self.restaurants = restaurants.loc[keep].reset_index(drop=True).copy()
        self.cuisine_features = cuisine_features.loc[keep, cuisine_columns].reset_index(
            drop=True
        ).copy()
        if not self.cuisine_features.empty:
            numeric_features = self.cuisine_features.apply(pd.to_numeric, errors="coerce")
            if numeric_features.isna().any().any():
                raise ValueError("Cuisine feature matrix contains non-numeric values")
            if not numeric_features.isin([0, 1]).all().all():
                raise ValueError("Cuisine feature matrix must contain only 0/1 values")
            self.cuisine_features = numeric_features.astype("int8")

        self.feature_weights = _validate_feature_weights(feature_weights)
        self.other_features = build_feature_representations(self.restaurants)

    @classmethod
    def from_files(
        cls,
        processed_path: str | Path | None = None,
        cuisine_features_path: str | Path | None = None,
        feature_weights: dict[str, float] | None = None,
    ) -> RecommendationEngine:
        restaurants, cuisine_features = load_recommendation_data(
            processed_path, cuisine_features_path
        )
        return cls(restaurants, cuisine_features, feature_weights)

    def _cosine_scores(
        self, block: pd.DataFrame, preferred_columns: Sequence[str]
    ) -> np.ndarray:
        if block.empty or not preferred_columns:
            return np.zeros(len(self.restaurants), dtype=float)
        query = np.zeros(block.shape[1], dtype=float)
        column_positions = {column: index for index, column in enumerate(block.columns)}
        for column in preferred_columns:
            position = column_positions.get(column)
            if position is not None:
                query[position] = 1.0
        if not query.any():
            return np.zeros(len(self.restaurants), dtype=float)
        return cosine_similarity(
            block.to_numpy(dtype=float), query.reshape(1, -1)
        ).ravel()

    def _similarity_scores(
        self,
        cuisines: list[str],
        price_range: int | None,
        city: str | None,
        locality: str | None,
    ) -> np.ndarray:
        active_blocks: list[tuple[str, np.ndarray]] = []
        if cuisines:
            active_blocks.append(
                (
                    "cuisines",
                    self._cosine_scores(
                        self.cuisine_features,
                        [f"cuisine__{cuisine}" for cuisine in cuisines],
                    ),
                )
            )
        if price_range is not None:
            active_blocks.append(
                (
                    "price_range",
                    self._cosine_scores(
                        self.other_features["price_range"],
                        [f"price_range__{price_range}"],
                    ),
                )
            )
        if city is not None:
            active_blocks.append(
                (
                    "city",
                    self._cosine_scores(
                        self.other_features["city"], [f"city__{city}"]
                    ),
                )
            )
        if locality is not None:
            active_blocks.append(
                (
                    "locality",
                    self._cosine_scores(
                        self.other_features["locality"], [f"locality__{locality}"]
                    ),
                )
            )

        total_weight = sum(
            self.feature_weights.get(name, 0.0) for name, _ in active_blocks
        )
        if total_weight == 0:
            return np.zeros(len(self.restaurants), dtype=float)
        weighted_scores = np.zeros(len(self.restaurants), dtype=float)
        for name, scores in active_blocks:
            weighted_scores += self.feature_weights.get(name, 0.0) * scores
        return weighted_scores / total_weight

    def recommend(
        self,
        *,
        cuisine: str | Sequence[str] | None = None,
        price_range: int | None = None,
        city: str | None = None,
        locality: str | None = None,
        table_booking: str | bool | None = None,
        online_delivery: str | bool | None = None,
        limit: int = 10,
    ) -> RecommendationResult:
        """Return distinct restaurants matching every supplied strict filter."""
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        cuisines = _normalize_cuisine_preferences(cuisine)
        normalized_city = normalize_text(city)
        normalized_locality = normalize_text(locality)
        booking = _normalize_service_preference(table_booking, "table_booking")
        delivery = _normalize_service_preference(online_delivery, "online_delivery")
        validated_price: int | None = None
        if price_range is not None:
            validated_price = int(validate_price_range(pd.Series([price_range])).iloc[0])

        mask = pd.Series(True, index=self.restaurants.index)
        if cuisines:
            matching_columns = [
                f"cuisine__{token}"
                for token in cuisines
                if f"cuisine__{token}" in self.cuisine_features.columns
            ]
            if not matching_columns:
                mask &= False
            else:
                mask &= self.cuisine_features[matching_columns].any(axis=1)
        if validated_price is not None:
            mask &= pd.to_numeric(
                self.restaurants["Price range"], errors="coerce"
            ).eq(validated_price)
        if normalized_city is not None:
            mask &= self.restaurants["City normalized"].eq(normalized_city).fillna(False)
        if normalized_locality is not None:
            mask &= self.restaurants["Locality normalized"].eq(
                normalized_locality
            ).fillna(False)
        if booking is not None:
            mask &= self.restaurants["Has Table booking"].eq(booking).fillna(False)
        if delivery is not None:
            mask &= self.restaurants["Has Online delivery"].eq(delivery).fillna(False)

        eligible = self.restaurants.loc[mask].copy()
        if eligible.empty:
            return RecommendationResult(
                recommendations=pd.DataFrame(columns=DISPLAY_COLUMNS),
                message=(
                    "No restaurants match all supplied filters. "
                    "Filters were not relaxed."
                ),
            )

        scores = self._similarity_scores(
            cuisines, validated_price, normalized_city, normalized_locality
        )
        eligible_positions = np.flatnonzero(mask.to_numpy())
        eligible["Similarity"] = scores[eligible_positions]
        ratings = pd.to_numeric(eligible["Aggregate rating"], errors="coerce")
        eligible["_rating_tiebreak"] = ratings.where(ratings.gt(0)).fillna(-1)
        eligible = eligible.sort_values(
            ["Similarity", "_rating_tiebreak", "Restaurant ID"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        eligible = eligible.drop_duplicates("Restaurant ID", keep="first").head(limit)
        result_columns = [column for column in DISPLAY_COLUMNS if column in eligible]
        recommendations = eligible[result_columns].reset_index(drop=True)
        return RecommendationResult(recommendations=recommendations)
