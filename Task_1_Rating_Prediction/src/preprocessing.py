"""Leakage-aware sklearn preprocessing factories for Task 1 regression features."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder, StandardScaler


TARGET_COLUMN = "Aggregate rating"
CUISINE_COLUMN = "Cuisines"
FORBIDDEN_INPUT_COLUMNS = frozenset(
    {
        TARGET_COLUMN,
        "Restaurant ID",
        "Restaurant Name",
        "Address",
        "Locality Verbose",
        "Switch to order menu",
        "Rating text",
        "Rating color",
        "Votes",
    }
)
SEMANTIC_CATEGORICAL_COLUMNS = frozenset({"Country Code"})
ModelConfiguration = Literal["linear_regression", "decision_tree"]


class CuisineMultiLabelEncoder(BaseEstimator, TransformerMixin):
    """Learn a multi-hot cuisine vocabulary on fit data and ignore unseen tokens."""

    def __init__(self, delimiter: str = ",") -> None:
        self.delimiter = delimiter

    def _tokenize(self, values: object) -> list[list[str]]:
        rows = np.asarray(values, dtype=object)
        if rows.ndim == 2:
            if rows.shape[1] != 1:
                raise ValueError("Cuisine encoder expects exactly one input column.")
            rows = rows[:, 0]
        tokenized: list[list[str]] = []
        for value in rows:
            if pd.isna(value) or not str(value).strip():
                tokenized.append(["Unknown"])
            else:
                tokenized.append(
                    [
                        token.strip()
                        for token in str(value).split(self.delimiter)
                        if token.strip()
                    ]
                )
        return tokenized

    def fit(self, X: object, y: object = None) -> CuisineMultiLabelEncoder:
        """Learn cuisine categories from the data passed to ``fit`` only."""
        self.encoder_ = MultiLabelBinarizer(sparse_output=True)
        self.encoder_.fit(self._tokenize(X))
        return self

    def transform(self, X: object) -> sparse.csr_matrix:
        """Return multi-hot features; unseen cuisines are ignored by the encoder."""
        if not hasattr(self, "encoder_"):
            raise RuntimeError("CuisineMultiLabelEncoder must be fitted before transform.")
        known_cuisines = set(self.encoder_.classes_)
        tokenized = [
            [token for token in row if token in known_cuisines]
            for row in self._tokenize(X)
        ]
        return self.encoder_.transform(tokenized).tocsr()

    def get_feature_names_out(
        self, input_features: object = None
    ) -> np.ndarray:
        """Return stable, prefixed names for learned cuisine indicators."""
        if not hasattr(self, "encoder_"):
            raise RuntimeError("CuisineMultiLabelEncoder must be fitted first.")
        return np.asarray(
            [f"cuisine__{name}" for name in self.encoder_.classes_], dtype=object
        )


def identify_feature_columns(
    X: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    """Identify numeric, categorical, and multi-label cuisine feature columns."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Preprocessing input must be a pandas DataFrame.")
    if X.empty or X.shape[1] == 0:
        raise ValueError("Preprocessing input must contain rows and feature columns.")
    forbidden = sorted(FORBIDDEN_INPUT_COLUMNS.intersection(X.columns))
    if forbidden:
        raise ValueError(
            "Target/leakage columns must not be passed as model inputs: "
            f"{forbidden}"
        )

    cuisine_columns = [CUISINE_COLUMN] if CUISINE_COLUMN in X.columns else []
    feature_columns = [column for column in X.columns if column not in cuisine_columns]
    categorical = list(
        X[feature_columns]
        .select_dtypes(include=["object", "string", "category", "bool"])
        .columns
    )
    for column in SEMANTIC_CATEGORICAL_COLUMNS:
        if column in feature_columns and column not in categorical:
            categorical.append(column)
    numeric = [
        column
        for column in X.select_dtypes(include=["number"]).columns
        if column not in categorical and column not in cuisine_columns
    ]
    unclassified = [
        column
        for column in feature_columns
        if column not in categorical and column not in numeric
    ]
    if unclassified:
        raise TypeError(f"Unable to classify feature columns: {unclassified}")
    return numeric, categorical, cuisine_columns


def make_preprocessor(
    X: pd.DataFrame,
    configuration: ModelConfiguration = "linear_regression",
) -> ColumnTransformer:
    """Create an unfitted training-only preprocessing transformer.

    Call ``fit``/``fit_transform`` only with training predictors. Apply the
    fitted result to validation/test predictors with ``transform``.
    """
    if configuration not in ("linear_regression", "decision_tree"):
        raise ValueError(f"Unsupported preprocessing configuration: {configuration}")
    numeric_columns, categorical_columns, cuisine_columns = identify_feature_columns(X)
    transformers: list[tuple[str, Pipeline | CuisineMultiLabelEncoder, list[str]]] = []

    if numeric_columns:
        numeric_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True))
        ]
        if configuration == "linear_regression":
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(
            ("numeric", Pipeline(steps=numeric_steps), numeric_columns)
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="constant",
                                fill_value="Unknown",
                                keep_empty_features=True,
                            ),
                        ),
                        (
                            "one_hot",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical_columns,
            )
        )
    if cuisine_columns:
        transformers.append(
            ("cuisines", CuisineMultiLabelEncoder(), cuisine_columns)
        )

    if not transformers:
        raise ValueError("No supported feature columns were identified.")
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def make_linear_regression_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create an unfitted pipeline with median imputation and scaled numerics."""
    return make_preprocessor(X, configuration="linear_regression")


def make_decision_tree_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create an unfitted pipeline with median imputation and unscaled numerics."""
    return make_preprocessor(X, configuration="decision_tree")
