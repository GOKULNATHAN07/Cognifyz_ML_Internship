import unittest

import pandas as pd

from src.feature_engineering import build_feature_representations
from src.preprocessing import (
    normalize_text,
    preprocess_restaurants,
    split_cuisines,
    validate_price_range,
    validate_restaurant_ids,
)


def sample_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Restaurant ID": [101, 102, 103],
            "Restaurant Name": ["Cafe One", "Cafe Two", "Cafe Three"],
            "City": [" New Delhi ", "GURGAON", "Noida"],
            "Locality": [" Connaught Place ", "Sector 1", "Sector 2"],
            "Longitude": [77.2, 0.0, 181.0],
            "Latitude": [28.6, 28.5, 28.0],
            "Cuisines": [" Italian,  Cafe ", None, "North Indian"],
            "Has Table booking": [" yes ", "NO", "Yes"],
            "Has Online delivery": ["No", " yes", "No"],
            "Price range": [1, 2, 4],
            "Aggregate rating": [4.1, 0.0, 3.5],
        }
    )


class PreprocessingTests(unittest.TestCase):
    def test_missing_cuisine_is_display_unknown_but_not_a_feature_token(self) -> None:
        processed = preprocess_restaurants(sample_frame())

        self.assertEqual(processed.loc[1, "Cuisines"], "Unknown")
        self.assertEqual(processed.loc[1, "Cuisine tokens"], [])
        self.assertTrue(processed.loc[1, "Cuisine missing"])
        features = build_feature_representations(processed)["cuisines"]
        self.assertEqual(int(features.iloc[1].sum()), 0)

    def test_cuisine_tokens_are_split_trimmed_normalized_and_deduplicated(self) -> None:
        self.assertEqual(
            split_cuisines(" Italian,  Cafe, italian ,, "),
            ["italian", "cafe"],
        )

    def test_text_normalization_collapses_whitespace_and_case(self) -> None:
        self.assertEqual(normalize_text("  New   DELHI "), "new delhi")
        self.assertIsNone(normalize_text("   "))

    def test_price_range_accepts_supported_values_and_rejects_others(self) -> None:
        validated = validate_price_range(pd.Series([1, 2, 3, 4]))

        self.assertEqual(validated.tolist(), [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            validate_price_range(pd.Series([1, 5]))

    def test_invalid_and_zero_coordinates_are_unavailable(self) -> None:
        processed = preprocess_restaurants(sample_frame())

        self.assertTrue(processed.loc[0, "Coordinates available"])
        self.assertFalse(processed.loc[1, "Coordinates available"])
        self.assertFalse(processed.loc[2, "Coordinates available"])
        self.assertTrue(pd.isna(processed.loc[1, "Latitude for distance"]))
        self.assertTrue(pd.isna(processed.loc[2, "Longitude for distance"]))

    def test_unrated_restaurants_are_retained_without_zero_rating(self) -> None:
        processed = preprocess_restaurants(sample_frame())

        self.assertEqual(len(processed), 3)
        self.assertTrue(pd.isna(processed.loc[1, "Aggregate rating"]))
        self.assertFalse(processed.loc[1, "Rating available"])
        self.assertEqual(processed.loc[0, "Aggregate rating"], 4.1)

    def test_restaurant_ids_must_be_unique(self) -> None:
        frame = sample_frame()
        validate_restaurant_ids(frame)
        frame.loc[2, "Restaurant ID"] = 102

        with self.assertRaises(ValueError):
            validate_restaurant_ids(frame)
        with self.assertRaises(ValueError):
            preprocess_restaurants(frame)


if __name__ == "__main__":
    unittest.main()
