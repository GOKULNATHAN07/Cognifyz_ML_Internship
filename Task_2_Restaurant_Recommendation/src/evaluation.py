"""Proxy-based quality checks for restaurant recommendation profiles."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from src.preprocessing import normalize_text, split_cuisines, validate_price_range
from src.recommender import RecommendationEngine


@dataclass(frozen=True)
class EvaluationProfile:
    """A named preference profile and its maximum result count."""

    name: str
    preferences: dict[str, object]
    limit: int = 5


@dataclass(frozen=True)
class EvaluationResults:
    """Per-profile metrics and catalogue-level recommendation counts."""

    profile_metrics: pd.DataFrame
    list_metrics: pd.DataFrame
    item_counts: pd.DataFrame
    repeated_items: pd.DataFrame
    never_recommended: pd.DataFrame
    catalogue_summary: dict[str, int | float]
    recommendations_by_profile: dict[str, pd.DataFrame]


EVALUATION_PROFILES = (
    EvaluationProfile(
        "P1 Italian, price 2, New Delhi",
        {"cuisine": "Italian", "price_range": 2, "city": "New Delhi"},
    ),
    EvaluationProfile(
        "P2 North Indian, price 3",
        {"cuisine": "North Indian", "price_range": 3},
    ),
    EvaluationProfile(
        "P3 Chinese, price 1, Gurgaon",
        {"cuisine": "Chinese", "price_range": 1, "city": "Gurgaon"},
    ),
    EvaluationProfile(
        "P4 Japanese, price 4, no location",
        {"cuisine": "Japanese", "price_range": 4},
    ),
    EvaluationProfile(
        "P5 price 2, online delivery Yes",
        {"price_range": 2, "online_delivery": "Yes"},
    ),
    EvaluationProfile("P6 no preferences", {}),
    EvaluationProfile(
        "P7 Connaught Place, table booking Yes",
        {"locality": "Connaught Place", "table_booking": "Yes"},
    ),
    EvaluationProfile(
        "P8 New Delhi, booking Yes, delivery No",
        {"city": "New Delhi", "table_booking": "Yes", "online_delivery": "No"},
    ),
)


def _cuisine_preferences(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, Sequence):
        values = list(value)
    else:
        return []
    return list(
        dict.fromkeys(
            token
            for item in values
            for token in split_cuisines(item)
            if token != "unknown"
        )
    )


def _service_value(value: object) -> str | None:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, bool):
        return "Yes" if value else "No"
    normalized = normalize_text(value)
    if normalized in {"yes", "y", "true", "1"}:
        return "Yes"
    if normalized in {"no", "n", "false", "0"}:
        return "No"
    return None


def _match_rate(
    recommendations: pd.DataFrame, predicate: pd.Series | list[bool]
) -> float | None:
    if recommendations.empty:
        return None
    return float(np.mean(predicate))


def _profile_match_metrics(
    preferences: dict[str, object], recommendations: pd.DataFrame
) -> dict[str, float | None]:
    rates: dict[str, float | None] = {
        "cuisine_match_rate": None,
        "price_range_match_rate": None,
        "city_match_rate": None,
        "locality_match_rate": None,
        "table_booking_match_rate": None,
        "online_delivery_match_rate": None,
    }

    cuisines = _cuisine_preferences(preferences.get("cuisine"))
    if cuisines:
        expected = set(cuisines)
        matches = recommendations["Cuisines"].map(
            lambda value: bool(
                expected.intersection(
                    token
                    for token in split_cuisines(value)
                    if token != "unknown"
                )
            )
        )
        rates["cuisine_match_rate"] = _match_rate(recommendations, matches)

    price = preferences.get("price_range")
    if price is not None:
        expected_price = int(validate_price_range(pd.Series([price])).iloc[0])
        rates["price_range_match_rate"] = _match_rate(
            recommendations,
            pd.to_numeric(recommendations["Price range"], errors="coerce").eq(
                expected_price
            ),
        )

    for field, column, metric in (
        ("city", "City", "city_match_rate"),
        ("locality", "Locality", "locality_match_rate"),
    ):
        expected_location = normalize_text(preferences.get(field))
        if expected_location is not None:
            matches = recommendations[column].map(
                lambda value: normalize_text(value) == expected_location
            )
            rates[metric] = _match_rate(recommendations, matches)

    for field, column, metric in (
        ("table_booking", "Has Table booking", "table_booking_match_rate"),
        ("online_delivery", "Has Online delivery", "online_delivery_match_rate"),
    ):
        expected_service = _service_value(preferences.get(field))
        if expected_service is not None:
            rates[metric] = _match_rate(
                recommendations,
                recommendations[column].eq(expected_service).fillna(False),
            )
    return rates


def _unique_cuisine_count(recommendations: pd.DataFrame) -> int:
    cuisines = {
        token
        for value in recommendations.get("Cuisines", pd.Series(dtype=str))
        for token in split_cuisines(value)
        if token != "unknown"
    }
    return len(cuisines)


def _list_metrics(
    profile: EvaluationProfile, recommendations: pd.DataFrame
) -> dict[str, object]:
    scores = pd.to_numeric(
        recommendations.get("Similarity", pd.Series(dtype=float)), errors="coerce"
    ).dropna()
    return {
        "profile": profile.name,
        "recommendation_count": len(recommendations),
        "unique_restaurant_ids": int(recommendations["Restaurant ID"].nunique()),
        "unique_cuisines": _unique_cuisine_count(recommendations),
        "unique_cities": int(recommendations["City"].nunique(dropna=True)),
        "repeated_ids_within_list": int(
            len(recommendations) - recommendations["Restaurant ID"].nunique()
        ),
        "similarity_mean": float(scores.mean()) if not scores.empty else None,
        "similarity_std": float(scores.std(ddof=0)) if not scores.empty else None,
        "similarity_min": float(scores.min()) if not scores.empty else None,
        "similarity_max": float(scores.max()) if not scores.empty else None,
        "perfect_similarity_count": int(np.isclose(scores, 1.0).sum()),
    }


def evaluate_profiles(
    engine: RecommendationEngine,
    profiles: Sequence[EvaluationProfile] = EVALUATION_PROFILES,
) -> EvaluationResults:
    """Measure preference match rates, list diversity, and catalogue coverage."""
    if not profiles:
        raise ValueError("At least one evaluation profile is required")
    names = [profile.name for profile in profiles]
    if len(set(names)) != len(names):
        raise ValueError("Evaluation profile names must be unique")

    profile_rows: list[dict[str, object]] = []
    list_rows: list[dict[str, object]] = []
    recommendation_records: list[dict[str, object]] = []
    recommendations_by_profile: dict[str, pd.DataFrame] = {}

    for profile in profiles:
        preference = profile.preferences
        result = engine.recommend(
            cuisine=cast(str | Sequence[str] | None, preference.get("cuisine")),
            price_range=cast(int | None, preference.get("price_range")),
            city=cast(str | None, preference.get("city")),
            locality=cast(str | None, preference.get("locality")),
            table_booking=cast(str | bool | None, preference.get("table_booking")),
            online_delivery=cast(str | bool | None, preference.get("online_delivery")),
            limit=profile.limit,
        )
        recommendations = result.recommendations.copy()
        recommendations_by_profile[profile.name] = recommendations
        profile_rows.append(
            {
                "profile": profile.name,
                "preference_fields": ", ".join(
                    key
                    for key, value in profile.preferences.items()
                    if value is not None
                    and not (isinstance(value, str) and normalize_text(value) is None)
                ),
                "recommendation_count": len(recommendations),
                "message": result.message,
                **_profile_match_metrics(profile.preferences, recommendations),
            }
        )
        list_rows.append(_list_metrics(profile, recommendations))
        for _, row in recommendations.iterrows():
            recommendation_records.append(
                {
                    "profile": profile.name,
                    "Restaurant ID": row["Restaurant ID"],
                    "Restaurant Name": row["Restaurant Name"],
                }
            )

    profile_metrics = pd.DataFrame(profile_rows)
    list_metrics = pd.DataFrame(list_rows)
    catalogue = engine.restaurants[
        ["Restaurant ID", "Restaurant Name", "Cuisines", "City"]
    ].drop_duplicates("Restaurant ID")
    all_ids = pd.Index(catalogue["Restaurant ID"])

    if recommendation_records:
        records = pd.DataFrame(recommendation_records)
        item_counts = (
            records.groupby(["Restaurant ID", "Restaurant Name"], as_index=False)
            .agg(
                recommendation_count=("profile", "size"),
                profiles=("profile", lambda values: ", ".join(values)),
            )
            .sort_values(
                ["recommendation_count", "Restaurant Name"],
                ascending=[False, True],
                kind="mergesort",
            )
            .reset_index(drop=True)
        )
    else:
        item_counts = pd.DataFrame(
            columns=[
                "Restaurant ID",
                "Restaurant Name",
                "recommendation_count",
                "profiles",
            ]
        )

    recommended_ids = pd.Index(item_counts["Restaurant ID"])
    never_recommended = catalogue.loc[
        ~catalogue["Restaurant ID"].isin(recommended_ids)
    ].reset_index(drop=True)
    repeated_items = item_counts.loc[
        pd.to_numeric(item_counts["recommendation_count"], errors="coerce").gt(1)
    ].reset_index(drop=True)
    recommended_unique = int(item_counts["Restaurant ID"].nunique())
    catalogue_count = int(all_ids.nunique())
    catalogue_summary: dict[str, int | float] = {
        "catalogue_restaurants": catalogue_count,
        "recommended_unique_restaurants": recommended_unique,
        "catalogue_coverage": (
            recommended_unique / catalogue_count if catalogue_count else 0.0
        ),
        "repeated_restaurant_count": int(len(repeated_items)),
        "never_recommended_count": int(len(never_recommended)),
        "within_profile_duplicate_count": int(
            list_metrics["repeated_ids_within_list"].sum()
        ),
    }
    return EvaluationResults(
        profile_metrics=profile_metrics,
        list_metrics=list_metrics,
        item_counts=item_counts,
        repeated_items=repeated_items,
        never_recommended=never_recommended,
        catalogue_summary=catalogue_summary,
        recommendations_by_profile=recommendations_by_profile,
    )


def similarity_component_diagnostics(
    engine: RecommendationEngine,
    profiles: Sequence[EvaluationProfile] = EVALUATION_PROFILES,
    results: EvaluationResults | None = None,
) -> pd.DataFrame:
    """Check which active cosine blocks produce perfect overall scores."""
    evaluation = results or evaluate_profiles(engine, profiles)
    rows: list[dict[str, object]] = []
    for profile in profiles:
        recommendations = evaluation.recommendations_by_profile[profile.name]
        perfect = recommendations.loc[
            np.isclose(pd.to_numeric(recommendations["Similarity"], errors="coerce"), 1.0)
        ]
        cuisine_tokens = _cuisine_preferences(profile.preferences.get("cuisine"))
        active_blocks: list[tuple[str, np.ndarray]] = []
        if cuisine_tokens:
            active_blocks.append(
                (
                    "cuisines",
                    engine._cosine_scores(
                        engine.cuisine_features,
                        [f"cuisine__{token}" for token in cuisine_tokens],
                    ),
                )
            )
        for key, matrix_name, prefix in (
            ("price_range", "price_range", "price_range"),
            ("city", "city", "city"),
            ("locality", "locality", "locality"),
        ):
            value = profile.preferences.get(key)
            normalized = normalize_text(value)
            if value is None or normalized is None:
                continue
            if key == "price_range":
                normalized = str(
                    int(validate_price_range(pd.Series([value])).iloc[0])
                )
            active_blocks.append(
                (
                    key,
                    engine._cosine_scores(
                        engine.other_features[matrix_name],
                        [f"{prefix}__{normalized}"],
                    ),
                )
            )

        per_block_perfect = {
            name: int(np.isclose(scores, 1.0).sum())
            for name, scores in active_blocks
        }
        restaurant_positions = {
            restaurant_id: index
            for index, restaurant_id in enumerate(engine.restaurants["Restaurant ID"])
        }
        perfect_positions = [
            restaurant_positions[restaurant_id]
            for restaurant_id in perfect["Restaurant ID"]
        ]
        all_blocks_match = bool(active_blocks) and all(
            np.isclose(scores[perfect_positions], 1.0).all()
            for _, scores in active_blocks
        ) if not perfect.empty else False
        rows.append(
            {
                "profile": profile.name,
                "active_similarity_blocks": ", ".join(name for name, _ in active_blocks),
                "perfect_similarity_count": len(perfect),
                "perfect_rows_match_all_active_blocks": all_blocks_match,
                "per_block_perfect_candidate_counts": per_block_perfect,
            }
        )
    return pd.DataFrame(rows)


def evaluate_edge_cases(engine: RecommendationEngine) -> pd.DataFrame:
    """Run deterministic, strict-filter and input-boundary checks."""
    checks: list[dict[str, object]] = []

    first = engine.recommend(cuisine="Italian", price_range=2)
    repeated = engine.recommend(cuisine="Italian", price_range=2)
    checks.append(
        {
            "case": "identical preferences are stable",
            "passed": first.recommendations.equals(repeated.recommendations),
            "details": f"same ordered IDs: {first.recommendations['Restaurant ID'].tolist()}",
        }
    )

    no_preferences = engine.recommend()
    checks.append(
        {
            "case": "missing optional preferences",
            "passed": not no_preferences.recommendations.empty,
            "details": f"returned {len(no_preferences.recommendations)} catalog results",
        }
    )

    unsupported = engine.recommend(cuisine="Cuisine Not In Dataset")
    checks.append(
        {
            "case": "unsupported cuisine",
            "passed": unsupported.recommendations.empty
            and unsupported.message is not None,
            "details": unsupported.message,
        }
    )

    try:
        engine.recommend(price_range=99)
    except ValueError as error:
        checks.append(
            {
                "case": "invalid price range",
                "passed": True,
                "details": str(error),
            }
        )
    else:
        checks.append(
            {
                "case": "invalid price range",
                "passed": False,
                "details": "Invalid price range was accepted",
            }
        )

    for case, preference in (
        ("unknown city", {"city": "City Not In Dataset"}),
        ("unknown locality", {"locality": "Locality Not In Dataset"}),
    ):
        if case == "unknown city":
            result = engine.recommend(city=cast(str, preference["city"]))
        else:
            result = engine.recommend(locality=cast(str, preference["locality"]))
        checks.append(
            {
                "case": case,
                "passed": result.recommendations.empty and result.message is not None,
                "details": result.message,
            }
        )

    whitespace = engine.recommend(cuisine="  ", city="  ", locality="\t")
    checks.append(
        {
            "case": "empty or whitespace-only preferences",
            "passed": whitespace.recommendations["Restaurant ID"].tolist()
            == no_preferences.recommendations["Restaurant ID"].tolist(),
            "details": (
                "Whitespace-only text is treated as an omitted preference; "
                "other preferences remain strict."
            ),
        }
    )

    requested = len(engine.restaurants) + 100
    over_request = engine.recommend(price_range=4, limit=requested)
    eligible_count = len(engine.recommend(price_range=4, limit=requested).recommendations)
    checks.append(
        {
            "case": "request exceeds eligible catalogue",
            "passed": len(over_request.recommendations) == eligible_count
            and eligible_count < requested,
            "details": f"requested {requested}; returned {eligible_count} eligible restaurants",
        }
    )

    no_match = engine.recommend(
        cuisine="Cuisine Not In Dataset", city="New Delhi"
    )
    checks.append(
        {
            "case": "no matching restaurants",
            "passed": no_match.recommendations.empty
            and no_match.message is not None
            and "not relaxed" in no_match.message,
            "details": no_match.message,
        }
    )
    return pd.DataFrame(checks)


def plot_evaluation_results(
    results: EvaluationResults, output_directory: str | Path
) -> list[Path]:
    """Save profile satisfaction, volume, diversity, and score plots."""
    import matplotlib.pyplot as plt

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    satisfaction_columns = [
        "cuisine_match_rate",
        "price_range_match_rate",
        "city_match_rate",
        "locality_match_rate",
        "table_booking_match_rate",
        "online_delivery_match_rate",
    ]
    satisfaction = results.profile_metrics[satisfaction_columns].mean().dropna()
    if not satisfaction.empty:
        figure, axis = plt.subplots(figsize=(10, 5))
        satisfaction.mul(100).plot(kind="bar", ax=axis, color="steelblue")
        axis.set_title("Preference Satisfaction Across Applicable Profiles")
        axis.set_ylabel("Match rate (%)")
        axis.set_ylim(0, 105)
        axis.tick_params(axis="x", rotation=30)
        figure.tight_layout()
        path = output_path / "preference_satisfaction_rates.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        created.append(path)

    figure, axis = plt.subplots(figsize=(11, 5))
    results.list_metrics.set_index("profile")["recommendation_count"].plot(
        kind="bar", ax=axis, color="darkorange"
    )
    axis.set_title("Recommendations Returned per Profile")
    axis.set_ylabel("Restaurant count")
    axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    path = output_path / "recommendations_per_profile.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    created.append(path)

    figure, axis = plt.subplots(figsize=(11, 5))
    results.list_metrics.set_index("profile")[
        ["unique_cuisines", "unique_cities"]
    ].plot(kind="bar", ax=axis)
    axis.set_title("Cuisine and City Diversity per Profile")
    axis.set_ylabel("Unique values in returned list")
    axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    path = output_path / "recommendation_diversity.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    created.append(path)

    score_series = [
        results.recommendations_by_profile[name]["Similarity"].dropna().to_numpy()
        for name in results.recommendations_by_profile
        if not results.recommendations_by_profile[name].empty
    ]
    score_labels = [
        name
        for name in results.recommendations_by_profile
        if not results.recommendations_by_profile[name].empty
    ]
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.boxplot(score_series, tick_labels=score_labels, showmeans=True)
    axis.set_title("Similarity Score Distribution by Profile")
    axis.set_ylabel("Weighted cosine similarity")
    axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    path = output_path / "similarity_score_distributions.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    created.append(path)

    figure, axis = plt.subplots(figsize=(10, 5))
    if results.repeated_items.empty:
        axis.text(0.5, 0.5, "No restaurants repeated across profiles", ha="center")
        axis.set_axis_off()
    else:
        top_repeated = results.repeated_items.head(10).sort_values(
            "recommendation_count"
        )
        axis.barh(
            top_repeated["Restaurant Name"],
            top_repeated["recommendation_count"],
            color="seagreen",
        )
        axis.set_xlabel("Number of profiles recommending restaurant")
        axis.set_title("Most Repeated Restaurants Across Profiles")
    figure.tight_layout()
    path = output_path / "repeated_recommendations_top10.png"
    figure.savefig(path, dpi=150)
    plt.close(figure)
    created.append(path)
    return created
