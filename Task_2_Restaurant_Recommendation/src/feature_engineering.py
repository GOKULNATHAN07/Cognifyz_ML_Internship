"""Build separate, unweighted content feature representations."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from typing import cast

import pandas as pd

from src.preprocessing import normalize_text


def _tokens_from_value(value: object) -> list[str]:
    if value is None or value is pd.NA or value is pd.NaT:
        return []
    if isinstance(value, (list, tuple, set)):
        raw_tokens = list(cast(Iterable[object], value))
    elif isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            decoded = value.split("|")
        raw_tokens = cast(list[object], decoded) if isinstance(decoded, list) else []
    else:
        return []

    tokens: list[str] = []
    for raw_token in raw_tokens:
        token = normalize_text(raw_token)
        if token is not None and token != "unknown" and token not in tokens:
            tokens.append(token)
    return tokens


def _categorical_one_hot(
    values: pd.Series, prefix: str, *, ordered_categories: Sequence[object] | None = None
) -> pd.DataFrame:
    normalized = values.map(normalize_text)
    if ordered_categories is not None:
        categories = [str(category) for category in ordered_categories]
        normalized = normalized.where(normalized.isin(categories))
        dummies = pd.get_dummies(
            pd.Categorical(normalized, categories=categories),
            dtype="int8",
        )
        dummies.index = values.index
    else:
        dummies = pd.get_dummies(normalized, dtype="int8")

    dummies.columns = [f"{prefix}__{column}" for column in dummies.columns]
    return dummies


def build_feature_representations(
    processed: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Return separate cuisine, price, city, and locality indicator matrices.

    Restaurant identifiers, names, addresses, ratings, votes, and raw costs are
    intentionally excluded from every returned feature matrix.
    """
    required = {
        "Cuisine tokens",
        "Price range",
        "City normalized",
        "Locality normalized",
    }
    missing = sorted(required.difference(processed.columns))
    if missing:
        raise ValueError(f"Processed data is missing feature columns: {missing}")

    token_rows: list[list[str]] = [
        _tokens_from_value(value)
        for value in processed["Cuisine tokens"].tolist()
    ]
    cuisine_columns = sorted(
        {f"cuisine__{token}" for tokens in token_rows for token in tokens}
    )
    cuisine_features = pd.DataFrame(
        0, index=processed.index, columns=cuisine_columns, dtype="int8"
    )
    for row_index, tokens in zip(processed.index, token_rows):
        for token in tokens:
            cuisine_features.at[row_index, f"cuisine__{token}"] = 1

    price_features = _categorical_one_hot(
        processed["Price range"], "price_range", ordered_categories=(1, 2, 3, 4)
    )
    city_features = _categorical_one_hot(
        processed["City normalized"], "city"
    )
    locality_features = _categorical_one_hot(
        processed["Locality normalized"], "locality"
    )

    return {
        "cuisines": cuisine_features,
        "price_range": price_features,
        "city": city_features,
        "locality": locality_features,
    }
