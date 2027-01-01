import unittest

import numpy as np
import pandas as pd

from src.feature_engineering import build_feature_representations
from src.recommender import RecommendationEngine


def sample_restaurants() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Restaurant ID": 1,
                "Restaurant Name": "Italian Cafe",
                "Cuisines": "Italian, Cafe",
                "Cuisine tokens": ["italian", "cafe"],
                "City": "New Delhi",
                "City normalized": "new delhi",
                "Locality": "Connaught Place",
                "Locality normalized": "connaught place",
                "Price range": 2,
                "Has Table booking": "Yes",
                "Has Online delivery": "No",
                "Aggregate rating": 4.2,
                "Average Cost for two": 500,
                "Currency": "INR",
            },
            {
                "Restaurant ID": 2,
                "Restaurant Name": "Italian Bistro",
                "Cuisines": "Italian",
                "Cuisine tokens": ["italian"],
                "City": "New Delhi",
                "City normalized": "new delhi",
                "Locality": "Saket",
                "Locality normalized": "saket",
                "Price range": 3,
                "Has Table booking": "No",
                "Has Online delivery": "Yes",
                "Aggregate rating": 4.8,
                "Average Cost for two": 700,
                "Currency": "INR",
            },
            {
                "Restaurant ID": 3,
                "Restaurant Name": "North Indian Kitchen",
                "Cuisines": "North Indian",
                "Cuisine tokens": ["north indian"],
                "City": "Gurgaon",
                "City normalized": "gurgaon",
                "Locality": "Sector One",
                "Locality normalized": "sector one",
                "Price range": 3,
                "Has Table booking": "Yes",
                "Has Online delivery": "Yes",
                "Aggregate rating": 4.4,
                "Average Cost for two": 600,
                "Currency": "INR",
            },
            {
                "Restaurant ID": 4,
                "Restaurant Name": "Chinese House",
                "Cuisines": "Chinese",
                "Cuisine tokens": ["chinese"],
                "City": "Gurgaon",
                "City normalized": "gurgaon",
                "Locality": "Sector Two",
                "Locality normalized": "sector two",
                "Price range": 1,
                "Has Table booking": "No",
                "Has Online delivery": "Yes",
                "Aggregate rating": 4.0,
                "Average Cost for two": 300,
                "Currency": "INR",
            },
            {
                "Restaurant ID": 5,
                "Restaurant Name": "Japanese Garden",
                "Cuisines": "Japanese",
                "Cuisine tokens": ["japanese"],
                "City": "Noida",
                "City normalized": "noida",
                "Locality": "Sector Three",
                "Locality normalized": "sector three",
                "Price range": 4,
                "Has Table booking": "Yes",
                "Has Online delivery": "No",
                "Aggregate rating": np.nan,
                "Average Cost for two": 900,
                "Currency": "INR",
            },
            {
                "Restaurant ID": 6,
                "Restaurant Name": "Italian No Rating",
                "Cuisines": "Italian",
                "Cuisine tokens": ["italian"],
                "City": "New Delhi",
                "City normalized": "new delhi",
                "Locality": "Connaught Place",
                "Locality normalized": "connaught place",
                "Price range": 2,
                "Has Table booking": "No",
                "Has Online delivery": "Yes",
                "Aggregate rating": np.nan,
                "Average Cost for two": 450,
                "Currency": "INR",
            },
        ]
    )


def make_engine(frame: pd.DataFrame | None = None) -> RecommendationEngine:
    restaurants = sample_restaurants() if frame is None else frame.copy()
    feature_frames = build_feature_representations(restaurants)
    cuisine_features = feature_frames["cuisines"].copy()
    cuisine_features.insert(0, "Restaurant ID", restaurants["Restaurant ID"].to_numpy())
    return RecommendationEngine(restaurants, cuisine_features)


class RecommendationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = make_engine()

    def test_cuisine_filter_matches_normalized_cuisine_token(self) -> None:
        result = self.engine.recommend(cuisine=" ITALIAN ")

        self.assertEqual(set(result.recommendations["Restaurant ID"]), {1, 2, 6})

    def test_price_filter_is_strict(self) -> None:
        result = self.engine.recommend(price_range=2)

        self.assertEqual(set(result.recommendations["Restaurant ID"]), {1, 6})
        self.assertTrue((result.recommendations["Price range"] == 2).all())

    def test_city_and_locality_filters_are_strict(self) -> None:
        city_result = self.engine.recommend(city=" GURGAON ")
        locality_result = self.engine.recommend(locality="Sector One")

        self.assertEqual(set(city_result.recommendations["Restaurant ID"]), {3, 4})
        self.assertEqual(locality_result.recommendations["Restaurant ID"].tolist(), [3])

    def test_optional_service_filters_accept_boolean_preferences(self) -> None:
        result = self.engine.recommend(online_delivery=True, table_booking=False)

        self.assertEqual(result.recommendations["Restaurant ID"].tolist(), [2, 4, 6])

    def test_cosine_similarity_ranks_exact_cuisine_profile_first(self) -> None:
        result = self.engine.recommend(cuisine="Italian")

        self.assertEqual(result.recommendations["Restaurant ID"].iloc[0], 2)
        self.assertAlmostEqual(result.recommendations["Similarity"].iloc[0], 1.0)
        self.assertGreater(
            result.recommendations["Similarity"].iloc[0],
            result.recommendations["Similarity"].iloc[-1],
        )

    def test_no_preference_returns_catalogue_without_forced_filters(self) -> None:
        result = self.engine.recommend(limit=10)

        self.assertEqual(len(result.recommendations), 6)
        self.assertEqual(result.recommendations["Similarity"].tolist(), [0.0] * 6)
        self.assertIsNone(result.message)

    def test_no_results_returns_message_without_relaxing_filters(self) -> None:
        result = self.engine.recommend(cuisine="Cuisine Not In Catalogue")

        self.assertTrue(result.recommendations.empty)
        self.assertIsNotNone(result.message)
        self.assertIn("Filters were not relaxed", result.message or "")

    def test_duplicate_ids_are_deduplicated_in_results(self) -> None:
        frame = sample_restaurants()
        duplicate = frame.iloc[[0]].copy()
        duplicate["Restaurant Name"] = "Duplicate row"
        frame = pd.concat([frame, duplicate], ignore_index=True)
        engine = make_engine(frame)

        result = engine.recommend(limit=20)

        self.assertEqual(result.recommendations["Restaurant ID"].nunique(), 6)
        self.assertEqual(len(result.recommendations), 6)

    def test_identical_preferences_produce_stable_results(self) -> None:
        first = self.engine.recommend(cuisine="Italian", price_range=2)
        second = self.engine.recommend(cuisine="Italian", price_range=2)

        pd.testing.assert_frame_equal(first.recommendations, second.recommendations)

    def test_unrated_restaurants_are_not_used_as_zero_rated_quality(self) -> None:
        result = self.engine.recommend(cuisine="Italian")

        self.assertEqual(result.recommendations["Restaurant ID"].iloc[0], 2)
        unrated = result.recommendations.loc[
            result.recommendations["Restaurant ID"] == 6, "Aggregate rating"
        ]
        self.assertTrue(unrated.isna().all())


if __name__ == "__main__":
    unittest.main()
