import unittest

import pandas as pd

from src.evaluation import (
    EVALUATION_PROFILES,
    evaluate_edge_cases,
    evaluate_profiles,
    plot_evaluation_results,
    similarity_component_diagnostics,
)
from src.recommender import RecommendationEngine


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = RecommendationEngine.from_files()
        cls.results = evaluate_profiles(cls.engine)

    def test_eight_evaluation_profiles_cover_supported_preferences(self) -> None:
        self.assertEqual(len(EVALUATION_PROFILES), 8)
        self.assertEqual(len(self.results.profile_metrics), 8)
        self.assertEqual(set(self.results.profile_metrics["profile"]), {
            profile.name for profile in EVALUATION_PROFILES
        })

    def test_profile_satisfaction_metrics_only_apply_supplied_preferences(self) -> None:
        p1 = self.results.profile_metrics.set_index("profile").loc[
            "P1 Italian, price 2, New Delhi"
        ]
        self.assertEqual(p1["cuisine_match_rate"], 1.0)
        self.assertEqual(p1["price_range_match_rate"], 1.0)
        self.assertEqual(p1["city_match_rate"], 1.0)
        self.assertTrue(pd.isna(p1["table_booking_match_rate"]))

        p5 = self.results.profile_metrics.set_index("profile").loc[
            "P5 price 2, online delivery Yes"
        ]
        self.assertEqual(p5["price_range_match_rate"], 1.0)
        self.assertEqual(p5["online_delivery_match_rate"], 1.0)
        self.assertTrue(pd.isna(p5["cuisine_match_rate"]))

    def test_catalogue_coverage_is_measured_from_unique_ids(self) -> None:
        summary = self.results.catalogue_summary

        self.assertEqual(summary["catalogue_restaurants"], 9551)
        self.assertGreaterEqual(summary["recommended_unique_restaurants"], 1)
        self.assertGreaterEqual(summary["never_recommended_count"], 0)
        self.assertEqual(
            summary["within_profile_duplicate_count"],
            0,
        )
        coverage = (
            summary["recommended_unique_restaurants"]
            / summary["catalogue_restaurants"]
        )
        self.assertAlmostEqual(summary["catalogue_coverage"], coverage)

    def test_recommendation_lists_have_no_duplicate_ids(self) -> None:
        for recommendations in self.results.recommendations_by_profile.values():
            self.assertEqual(
                recommendations["Restaurant ID"].nunique(),
                len(recommendations),
            )

    def test_perfect_similarity_scores_match_active_feature_blocks(self) -> None:
        diagnostics = similarity_component_diagnostics(
            self.engine, EVALUATION_PROFILES, self.results
        )
        for _, row in diagnostics.iterrows():
            if row["perfect_similarity_count"]:
                self.assertTrue(row["perfect_rows_match_all_active_blocks"])

    def test_edge_cases_are_stable_and_strict(self) -> None:
        edge_cases = evaluate_edge_cases(self.engine).set_index("case")
        self.assertTrue(edge_cases["passed"].all())
        self.assertTrue(edge_cases.loc["unsupported cuisine", "passed"])
        self.assertTrue(edge_cases.loc["invalid price range", "passed"])
        self.assertTrue(edge_cases.loc["unknown city", "passed"])
        self.assertTrue(edge_cases.loc["unknown locality", "passed"])

    def test_empty_preference_matches_no_preference_results(self) -> None:
        no_preferences = self.engine.recommend(limit=10)
        whitespace = self.engine.recommend(cuisine="  ", city="\t", locality="\n")

        pd.testing.assert_frame_equal(
            no_preferences.recommendations,
            whitespace.recommendations,
        )

    def test_overlarge_limit_returns_all_eligible_or_available_results(self) -> None:
        requested = len(self.engine.restaurants) + 100
        result = self.engine.recommend(price_range=4, limit=requested)
        eligible = len(self.engine.restaurants[
            self.engine.restaurants["Price range"] == 4
        ])

        self.assertEqual(len(result.recommendations), eligible)
        self.assertLess(len(result.recommendations), requested)


if __name__ == "__main__":
    unittest.main()
