"""Investigate Task 1 target, leakage, text, cost, and feature suitability."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from typing import Sequence, TypedDict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_DIR / "data" / "raw" / "Dataset .csv"
REPORT_PATH = PROJECT_DIR / "outputs" / "reports" / "data_quality_decision_report.txt"
GRAPH_DIR = PROJECT_DIR / "outputs" / "graphs"
GRAPH_NAMES = (
    "rating_votes_relationship.png",
    "rating_label_relationship.png",
    "unicode_affected_counts.png",
    "cost_distribution.png",
    "cost_by_currency.png",
    "highest_cost_records.png",
)
TARGET = "Aggregate rating"
RATING_TEXT = "Rating text"
RATING_COLOR = "Rating color"
VOTES = "Votes"
COST = "Average Cost for two"
CURRENCY = "Currency"
REPLACEMENT_CHARACTER = "\ufffd"


class TargetInfo(TypedDict):
    zero_count: int
    positive_count: int
    not_rated_count: int
    zero_and_not_rated: int
    zero_without_not_rated: int
    not_rated_with_positive: int
    unrated_percent: float
    zero_rows: pd.DataFrame


class LabelRelationship(TypedDict):
    target_count: int
    label_count: int
    max_labels_per_target: int
    targets_with_multiple_labels: int
    max_targets_per_label: int
    labels_per_target: pd.Series
    targets_per_label: pd.Series


class VoteRelationship(TypedDict):
    pearson_all: float
    spearman_all: float
    pearson_positive_target: float
    spearman_positive_target: float
    zero_target_votes_median: float
    positive_target_votes_median: float
    zero_target_votes_mean: float
    positive_target_votes_mean: float
    zero_vote_count: int
    positive_vote_count: int


class RelationshipInfo(TypedDict):
    rating_text: LabelRelationship
    rating_color: LabelRelationship
    votes: VoteRelationship


class UnicodeColumnInfo(TypedDict):
    cell_count: int
    distinct_values: int
    samples: list[str]


class UnicodeInfo(TypedDict):
    affected: dict[str, UnicodeColumnInfo]
    marker_byte_count: int
    strict_utf8: bool
    bom: bool
    mojibake_signatures: dict[str, int]


class CostInfo(TypedDict):
    series: pd.Series
    quantiles: pd.Series
    q1: float
    q3: float
    iqr: float
    overall_iqr_fence: float
    overall_iqr_outliers: int
    negative_count: int
    zero_count: int
    top: pd.DataFrame
    by_currency: pd.DataFrame


FEATURE_DECISIONS = {
    "Restaurant ID": (
        "Low direct; may memorize restaurants",
        "Indirect proxy / memorization risk",
        "Available only if restaurant is already identified",
        "Exclude from baseline predictors",
        "An identifier is not an intrinsic restaurant attribute and can leak "
        "entity-specific information across random splits.",
    ),
    "Restaurant Name": (
        "Potential brand signal, but high-cardinality",
        "Indirect proxy / memorization risk",
        "Usually known for an existing restaurant",
        "Exclude initially; reconsider only with entity-aware validation",
        "Name may identify a chain or encode location, but exact-name learning "
        "can memorize records.",
    ),
    "Country Code": (
        "Useful geographic context",
        "No direct target derivation identified",
        "Generally available",
        "Treat as categorical, not an ordered number",
        "Numeric codes label countries; distances between codes have no meaning.",
    ),
    "City": (
        "Useful geographic context",
        "Possible geographic proxy / split sensitivity",
        "Generally available",
        "Categorical encoding; validate across cities",
        "May capture market-level differences; random splits can overstate "
        "generalization to unseen cities.",
    ),
    "Address": (
        "Potentially useful location detail",
        "High-cardinality identity proxy",
        "May be available for listed restaurants",
        "Exclude raw address initially; prefer validated location features",
        "Near-unique text encourages memorization and overlaps with locality "
        "and coordinates.",
    ),
    "Locality": (
        "Useful neighborhood context",
        "Possible geographic proxy / split sensitivity",
        "Generally available",
        "Consider one locality field; validate across locations",
        "Neighborhoods can correlate with ratings and may not transfer to unseen "
        "areas.",
    ),
    "Locality Verbose": (
        "Useful but overlaps with Locality and City",
        "Redundant geographic proxy",
        "Generally available",
        "Prefer either this or a simpler locality representation, not both",
        "Contains a verbose hierarchy that overlaps other location columns.",
    ),
    "Longitude": (
        "Useful spatial signal",
        "Possible geographic proxy / split sensitivity",
        "Generally available for a known location",
        "Use with Latitude; evaluate geographic generalization",
        "Coordinates describe location but may encode region-specific effects.",
    ),
    "Latitude": (
        "Useful spatial signal",
        "Possible geographic proxy / split sensitivity",
        "Generally available for a known location",
        "Use with Longitude; evaluate geographic generalization",
        "Coordinates describe location but may encode region-specific effects.",
    ),
    "Cuisines": (
        "Likely useful restaurant characteristic",
        "No direct target derivation identified",
        "Generally available from a listing",
        "Handle as multi-label categorical text; inspect missing entries",
        "Cuisine categories can explain preference differences; avoid assuming a "
        "single category where multiple are listed.",
    ),
    "Average Cost for two": (
        "Potentially useful price-position signal",
        "No direct rating derivation identified",
        "Usually available only when price information is published",
        "Review extremes; interpret together with Currency before any scaling",
        "This field is strongly skewed and mixes monetary units across currencies.",
    ),
    "Currency": (
        "Context needed to interpret cost",
        "No direct target derivation identified",
        "Available with cost listings",
        "Treat as categorical; do not compare raw costs across currencies",
        "Currency units differ, so the cost number is not comparable across "
        "currencies without a documented conversion basis.",
    ),
    "Has Table booking": (
        "Potentially useful service attribute",
        "No direct target derivation identified",
        "Generally available from a listing",
        "Categorical; verify its definition and coverage",
        "A listing attribute, though it may vary by platform or time.",
    ),
    "Has Online delivery": (
        "Potentially useful service attribute",
        "No direct target derivation identified",
        "Generally available from a listing",
        "Categorical; verify its definition and coverage",
        "Availability may differ by platform or time.",
    ),
    "Is delivering now": (
        "Potentially useful for a real-time task",
        "Temporal / snapshot leakage risk",
        "Only available at prediction time if queried live",
        "Exclude for static rating prediction unless prediction-time availability "
        "is established",
        "A transient status may not be known when ratings are predicted and may "
        "change after this dataset snapshot.",
    ),
    "Switch to order menu": (
        "None in this dataset",
        "None identified",
        "Observed value is constant",
        "Exclude as a constant feature",
        "A constant column cannot distinguish records in the inspected data.",
    ),
    "Price range": (
        "Potentially useful coarse price category",
        "No direct rating derivation identified",
        "May be known if the listing is already priced",
        "Consider as categorical/ordinal only after confirming its meaning",
        "Could overlap with cost and may not be available before a price is set.",
    ),
    "Aggregate rating": (
        "Target variable",
        "Direct target",
        "Unavailable before the rating is predicted",
        "Keep as y only; never include as an input",
        "This is the outcome the task intends to predict.",
    ),
    "Rating color": (
        "No legitimate pre-rating usefulness",
        "Direct target-derived leakage",
        "Unavailable before the rating exists",
        "Exclude from predictors",
        "Observed values map to target rating bands and describe the rating.",
    ),
    "Rating text": (
        "No legitimate pre-rating usefulness",
        "Direct target-derived leakage",
        "Unavailable before the rating exists",
        "Exclude from predictors",
        "Observed labels include 'Not rated' for all zero-target rows and rating "
        "descriptors for rated rows.",
    ),
    "Votes": (
        "Potential popularity / confidence signal",
        "Strong outcome-time leakage risk",
        "Availability at the intended prediction time is unverified",
        "Exclude for a prospective rating prediction unless its timestamp and "
        "pre-rating availability are established",
        "Vote counts can accumulate after ratings are submitted and are strongly "
        "associated with whether a rating exists.",
    ),
}


def load_dataset(path: Path) -> tuple[pd.DataFrame, bytes]:
    """Read the CSV strictly as UTF-8 while retaining its original bytes."""
    try:
        raw_bytes = path.read_bytes()
        raw_bytes.decode("utf-8-sig", errors="strict")
        frame = pd.read_csv(path, encoding="utf-8-sig", encoding_errors="strict")
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise RuntimeError(f"Unable to read dataset {path}: {error}") from error
    return frame, raw_bytes


def validate_schema(frame: pd.DataFrame) -> None:
    """Fail clearly if the inspected dataset does not have the requested fields."""
    missing = sorted(set(FEATURE_DECISIONS) - set(frame.columns))
    unexpected = sorted(set(frame.columns) - set(FEATURE_DECISIONS))
    if missing or unexpected or len(frame.columns) != len(FEATURE_DECISIONS):
        raise ValueError(
            "Dataset schema differs from the 21-column feature assessment. "
            f"Missing columns: {missing}; unexpected columns: {unexpected}; "
            f"observed count: {len(frame.columns)}."
        )


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def escaped(value: object) -> str:
    """Render a value safely, making replacement characters and controls visible."""
    return ascii(value)


def markdown_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def markdown_table(
    headers: Sequence[object], rows: Sequence[Sequence[object]]
) -> str:
    lines = [
        "| " + " | ".join(markdown_cell(value) for value in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(markdown_cell(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def analyze_target(frame: pd.DataFrame) -> TargetInfo:
    target = frame[TARGET]
    zero_mask = target.eq(0)
    positive_mask = target.gt(0)
    not_rated_mask = frame[RATING_TEXT].astype("string").str.strip().str.casefold().eq(
        "not rated"
    )
    return {
        "zero_count": int(zero_mask.sum()),
        "positive_count": int(positive_mask.sum()),
        "not_rated_count": int(not_rated_mask.sum()),
        "zero_and_not_rated": int((zero_mask & not_rated_mask).sum()),
        "zero_without_not_rated": int((zero_mask & ~not_rated_mask).sum()),
        "not_rated_with_positive": int((not_rated_mask & positive_mask).sum()),
        "unrated_percent": float(zero_mask.mean() * 100),
        "zero_rows": frame.loc[zero_mask],
    }


def analyze_rating_labels(frame: pd.DataFrame) -> RelationshipInfo:
    target = frame[TARGET]
    labels: dict[str, LabelRelationship] = {}
    for column in (RATING_TEXT, RATING_COLOR):
        paired = frame[[TARGET, column]].dropna()
        distinct_per_target = paired.groupby(TARGET)[column].nunique()
        distinct_targets_per_label = paired.groupby(column)[TARGET].nunique()
        labels[column] = {
            "target_count": int(paired[TARGET].nunique()),
            "label_count": int(paired[column].nunique()),
            "max_labels_per_target": int(distinct_per_target.max()),
            "targets_with_multiple_labels": int((distinct_per_target > 1).sum()),
            "max_targets_per_label": int(distinct_targets_per_label.max()),
            "labels_per_target": distinct_per_target,
            "targets_per_label": distinct_targets_per_label,
        }

    votes = pd.to_numeric(frame[VOTES], errors="coerce")
    votes_info: VoteRelationship = {
        "pearson_all": float(votes.corr(target, method="pearson")),
        "spearman_all": float(votes.corr(target, method="spearman")),
        "pearson_positive_target": float(
            votes.loc[target.gt(0)].corr(target.loc[target.gt(0)], method="pearson")
        ),
        "spearman_positive_target": float(
            votes.loc[target.gt(0)].corr(
                target.loc[target.gt(0)], method="spearman"
            )
        ),
        "zero_target_votes_median": float(votes.loc[target.eq(0)].median()),
        "positive_target_votes_median": float(votes.loc[target.gt(0)].median()),
        "zero_target_votes_mean": float(votes.loc[target.eq(0)].mean()),
        "positive_target_votes_mean": float(votes.loc[target.gt(0)].mean()),
        "zero_vote_count": int(votes.eq(0).sum()),
        "positive_vote_count": int(votes.gt(0).sum()),
    }
    return {
        "rating_text": labels[RATING_TEXT],
        "rating_color": labels[RATING_COLOR],
        "votes": votes_info,
    }


def analyze_unicode(frame: pd.DataFrame, raw_bytes: bytes) -> UnicodeInfo:
    affected: dict[str, UnicodeColumnInfo] = {}
    marker = REPLACEMENT_CHARACTER
    for column in frame.columns:
        if not pd.api.types.is_string_dtype(frame[column].dtype):
            continue
        contains_marker = frame[column].astype("string").str.contains(
            marker, regex=False, na=False
        )
        if not contains_marker.any():
            continue
        sample_values = (
            frame.loc[contains_marker, column]
            .drop_duplicates()
            .head(5)
            .tolist()
        )
        affected[str(column)] = {
            "cell_count": int(contains_marker.sum()),
            "distinct_values": int(frame.loc[contains_marker, column].nunique()),
            "samples": [escaped(value) for value in sample_values],
        }

    marker_bytes = marker.encode("utf-8")
    strict_utf8 = True
    try:
        raw_bytes.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError:
        strict_utf8 = False
    mojibake_signatures: dict[str, int] = {}
    text_columns = [
        column
        for column in frame.columns
        if pd.api.types.is_string_dtype(frame[column].dtype)
    ]
    for signature in ("Ã", "Â", "â€"):
        count = 0
        for column in text_columns:
            matches = frame[column].astype("string").str.contains(
                signature, regex=False, na=False
            )
            count += int(matches.sum())
        mojibake_signatures[signature] = count
    return {
        "affected": affected,
        "marker_byte_count": raw_bytes.count(marker_bytes),
        "strict_utf8": strict_utf8,
        "bom": raw_bytes.startswith(b"\xef\xbb\xbf"),
        "mojibake_signatures": mojibake_signatures,
    }


def analyze_costs(frame: pd.DataFrame) -> CostInfo:
    cost = pd.to_numeric(frame[COST], errors="coerce")
    quantiles = cost.quantile([0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.999])
    q1 = float(cost.quantile(0.25))
    q3 = float(cost.quantile(0.75))
    iqr = q3 - q1
    upper_fence = q3 + 1.5 * iqr
    top = frame.nlargest(20, COST)[
        ["Restaurant Name", CURRENCY, "City", "Locality", COST, "Price range"]
    ].copy()
    by_currency = (
        frame.assign(_cost=cost)
        .groupby(CURRENCY, dropna=False)
        .agg(
            records=("_cost", "size"),
            zero_costs=("_cost", lambda values: int(values.eq(0).sum())),
            negative_costs=("_cost", lambda values: int(values.lt(0).sum())),
            median=("_cost", "median"),
            mean=("_cost", "mean"),
            p95=("_cost", lambda values: values.quantile(0.95)),
            p99=("_cost", lambda values: values.quantile(0.99)),
            maximum=("_cost", "max"),
            iqr_upper_fence=(
                "_cost",
                lambda values: values.quantile(0.75)
                + 1.5 * (values.quantile(0.75) - values.quantile(0.25)),
            ),
            distinct_costs=("_cost", "nunique"),
        )
        .sort_values("records", ascending=False)
    )
    by_currency["above_currency_iqr_fence"] = [
        int(
            (
                frame.loc[frame[CURRENCY].eq(currency), COST]
                > by_currency.loc[currency, "iqr_upper_fence"]
            ).sum()
        )
        for currency in by_currency.index
    ]
    currency_fences = by_currency["iqr_upper_fence"].to_dict()
    top["Currency IQR upper fence"] = top.apply(
        lambda row: currency_fences[row[CURRENCY]], axis=1
    )
    top["Above currency IQR fence"] = (
        top[COST] > top["Currency IQR upper fence"]
    )
    return {
        "series": cost,
        "quantiles": quantiles,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "overall_iqr_fence": upper_fence,
        "overall_iqr_outliers": int((cost > upper_fence).sum()),
        "negative_count": int(cost.lt(0).sum()),
        "zero_count": int(cost.eq(0).sum()),
        "top": top,
        "by_currency": by_currency,
    }


def feature_rows(frame: pd.DataFrame) -> list[list[str]]:
    rows = []
    for column in frame.columns:
        usefulness, leakage, availability, treatment, explanation = (
            FEATURE_DECISIONS[str(column)]
        )
        rows.append(
            [
                str(column),
                str(frame[column].dtype),
                usefulness,
                leakage,
                availability,
                treatment,
                explanation,
            ]
        )
    return rows


def make_report(
    path: Path,
    frame: pd.DataFrame,
    raw_bytes: bytes,
    target_info: TargetInfo,
    relationships: RelationshipInfo,
    unicode_info: UnicodeInfo,
    cost_info: CostInfo,
) -> str:
    percentiles = cost_info["quantiles"]
    top_rows = []
    for _, row in cost_info["top"].iterrows():
        top_rows.append(
            [
                escaped(row["Restaurant Name"]),
                escaped(row[CURRENCY]),
                escaped(row["City"]),
                escaped(row["Locality"]),
                int(row[COST]),
                row["Price range"],
                f"{row['Currency IQR upper fence']:,.2f}",
                bool(row["Above currency IQR fence"]),
            ]
        )

    cost_rows = []
    for currency, row in cost_info["by_currency"].iterrows():
        cost_rows.append(
            [
                escaped(currency),
                int(row["records"]),
                int(row["zero_costs"]),
                int(row["negative_costs"]),
                f"{row['median']:,.2f}",
                f"{row['mean']:,.2f}",
                f"{row['p95']:,.2f}",
                f"{row['p99']:,.2f}",
                f"{row['maximum']:,.2f}",
                f"{row['iqr_upper_fence']:,.2f}",
                int(row["above_currency_iqr_fence"]),
            ]
        )

    unicode_rows = []
    for column, details in unicode_info["affected"].items():
        unicode_rows.append(
            [
                column,
                details["cell_count"],
                details["distinct_values"],
                "; ".join(details["samples"]),
            ]
        )

    label_lines = []
    label_relationships = [
        (RATING_TEXT, relationships["rating_text"]),
        (RATING_COLOR, relationships["rating_color"]),
    ]
    for column, details in label_relationships:
        label_lines.extend(
            [
                f"{column}: {details['label_count']} distinct labels across "
                f"{details['target_count']} observed target values.",
                f"  Target values with >1 observed {column} label: "
                f"{details['targets_with_multiple_labels']}; maximum labels per "
                f"target: {details['max_labels_per_target']}.",
                f"  Maximum target values mapped to one {column} label: "
                f"{details['max_targets_per_label']}.",
                "  Distinct label count by target value: "
                f"{details['labels_per_target'].to_dict()}",
                "  Distinct target count by label: "
                f"{details['targets_per_label'].to_dict()}",
            ]
        )

    votes = relationships["votes"]
    feature_table = markdown_table(
        [
            "Feature name",
            "Data type",
            "Predictive usefulness",
            "Data leakage risk",
            "Availability at prediction time",
            "Recommended treatment",
            "Explanation",
        ],
        feature_rows(frame),
    )

    affected_cell_total = sum(
        details["cell_count"] for details in unicode_info["affected"].values()
    )
    zero_percent = float(target_info["unrated_percent"])
    top_currency_outliers = cost_info["top"].loc[
        cost_info["top"]["Above currency IQR fence"]
    ]
    if (
        target_info["zero_count"] == target_info["zero_and_not_rated"]
        and target_info["not_rated_with_positive"] == 0
    ):
        zero_interpretation = (
            "All zero-valued targets are labeled 'Not rated', and no positive "
            "target has that label. In this dataset, zero is a sentinel for an "
            "unrated restaurant, not an observed numeric rating."
        )
    else:
        zero_interpretation = (
            "Zero and 'Not rated' are not a perfect one-to-one match in the "
            "observed data; inspect the cross-tab and representative records "
            "before deciding how zero should be interpreted."
        )
    return "\n".join(
        [
            "TARGETED DATA QUALITY INVESTIGATION",
            "=" * 100,
            f"Dataset: {path.name}",
            f"Path: {path}",
            f"Shape: {len(frame)} rows x {len(frame.columns)} columns",
            f"DataFrame source-value fingerprint (SHA-256 of source bytes): "
            f"{sha256(raw_bytes)}",
            "No source data was changed, cleaned, transformed, or removed.",
            "",
            "1. ZERO-RATING INVESTIGATION",
            "-" * 100,
            f"Aggregate rating = 0: {target_info['zero_count']} records "
            f"({zero_percent:.2f}%).",
            f"Aggregate rating > 0: {target_info['positive_count']} records "
            f"({target_info['positive_count'] / len(frame) * 100:.2f}%).",
            f"Rating text = 'Not rated': {target_info['not_rated_count']} records.",
            f"Zero rating AND 'Not rated': {target_info['zero_and_not_rated']}.",
            f"Zero rating with another/missing Rating text: "
            f"{target_info['zero_without_not_rated']}.",
            f"Positive rating labeled 'Not rated': "
            f"{target_info['not_rated_with_positive']}.",
            f"Interpretation: {zero_interpretation} Rows are retained unchanged.",
            markdown_table(
                ["Aggregate rating = 0", "Rating text", "Record count"],
                [
                    [0, escaped(label), int(count)]
                    for label, count in target_info["zero_rows"][RATING_TEXT]
                    .value_counts(dropna=False)
                    .items()
                ],
            ),
            "Representative zero-rating records:",
            markdown_table(
                [
                    column
                    for column in (
                        "Restaurant Name",
                        "City",
                        "Cuisines",
                        TARGET,
                        RATING_TEXT,
                        VOTES,
                    )
                ],
                [
                    [escaped(value) for value in row]
                    for row in target_info["zero_rows"][
                        [
                            "Restaurant Name",
                            "City",
                            "Cuisines",
                            TARGET,
                            RATING_TEXT,
                            VOTES,
                        ]
                    ]
                    .head(10)
                    .itertuples(index=False, name=None)
                ],
            ),
            "",
            "2. LEAKAGE AND TARGET RELATIONSHIPS",
            "-" * 100,
            *label_lines,
            "Observed label mapping supports treating Rating text and Rating "
            "color as post-outcome descriptors rather than predictors.",
            f"Votes vs Aggregate rating (Pearson, all records): "
            f"{votes['pearson_all']:.4f}.",
            f"Votes vs Aggregate rating (Spearman, all records): "
            f"{votes['spearman_all']:.4f}.",
            f"Votes vs positive Aggregate rating only (Pearson): "
            f"{votes['pearson_positive_target']:.4f}.",
            f"Votes vs positive Aggregate rating only (Spearman): "
            f"{votes['spearman_positive_target']:.4f}.",
            f"Votes median / mean for zero-rating records: "
            f"{votes['zero_target_votes_median']:,.2f} / "
            f"{votes['zero_target_votes_mean']:,.2f}.",
            f"Votes median / mean for positive-rating records: "
            f"{votes['positive_target_votes_median']:,.2f} / "
            f"{votes['positive_target_votes_mean']:,.2f}.",
            f"Records with zero votes: {votes['zero_vote_count']}; with positive "
            f"votes: {votes['positive_vote_count']}.",
            "Interpretation: correlation is descriptive, not causal. Votes may "
            "accrue after ratings and require a timestamp or product scenario to "
            "establish their availability; exclude for a prospective prediction "
            "unless pre-rating availability is demonstrated.",
            "Other leakage or suitability concerns: Aggregate rating is the "
            "target; Restaurant ID/name and high-cardinality location fields may "
            "memorize entities; Is delivering now is snapshot-dependent; "
            "Switch to order menu is constant. Cost, price range, and currency "
            "are related price descriptors, not observed direct rating labels.",
            "",
            "3. UNICODE / TEXT ENCODING INVESTIGATION",
            "-" * 100,
            f"UTF-8 BOM present: {unicode_info['bom']}.",
            f"Entire source byte stream decodes strictly as UTF-8: "
            f"{unicode_info['strict_utf8']}.",
            f"UTF-8 encodings of U+FFFD present in original bytes: "
            f"{unicode_info['marker_byte_count']}.",
            f"DataFrame cells affected: {affected_cell_total} across "
            f"{len(unicode_info['affected'])} columns.",
            markdown_table(
                ["Column", "Affected records/cells", "Distinct affected values", "Representative values (escaped)"],
                unicode_rows,
            ),
            "Recoverability: the literal U+FFFD marker is present in the source "
            "CSV bytes and strict UTF-8 decoding succeeds. U+FFFD commonly marks "
            "a character already replaced during an earlier decode/encode step; "
            "the original character is not encoded in that marker and cannot be "
            "recovered from this CSV alone. It is not safe to substitute a "
            "different codec and guess. Consult an authoritative upstream copy "
            "to recover those characters. No replacements were made.",
            "Counts of common mojibake signatures in text columns: "
            f"{unicode_info['mojibake_signatures']}. These counts alone do not "
            "establish whether any text can be reversed.",
            "",
            "4. AVERAGE COST FOR TWO INVESTIGATION",
            "-" * 100,
            f"Minimum: {cost_info['series'].min():,.2f}; maximum: "
            f"{cost_info['series'].max():,.2f}; mean: "
            f"{cost_info['series'].mean():,.2f}; median: "
            f"{cost_info['series'].median():,.2f}.",
            "Percentiles (values remain in the dataset's native, mixed currency "
            "units):",
            ", ".join(
                f"P{percentile * 100:g}={value:,.2f}"
                for percentile, value in percentiles.items()
            ),
            f"Zero cost records: {cost_info['zero_count']}; negative cost "
            f"records: {cost_info['negative_count']}.",
            f"Overall Tukey high-outlier reference (Q3 + 1.5*IQR): "
            f"{cost_info['overall_iqr_fence']:,.2f}; records above: "
            f"{cost_info['overall_iqr_outliers']}. This is a screening rule, not "
            "a validity judgment.",
            "Twenty highest records (raw numeric costs; currency shown because "
            "amounts across currencies are not directly comparable):",
            f"Among these 20 records, "
            f"{int(cost_info['top']['Above currency IQR fence'].sum())} exceed "
            "their own currency-specific IQR upper fence: "
            + (
                "; ".join(
                    f"{escaped(row['Restaurant Name'])} "
                    f"({int(row[COST]):,} {escaped(row[CURRENCY])})"
                    for _, row in top_currency_outliers.iterrows()
                )
                if not top_currency_outliers.empty
                else "none"
            ),
            markdown_table(
                [
                    "Restaurant Name",
                    "Currency",
                    "City",
                    "Locality",
                    "Average Cost for two",
                    "Price range",
                    "Currency IQR upper fence",
                    "Above currency IQR fence",
                ],
                top_rows,
            ),
            "Cost summary within each currency (native units; use within-currency "
            "statistics only, not as exchange-rate comparisons):",
            markdown_table(
                [
                    "Currency",
                    "Records",
                    "Zero",
                    "Negative",
                    "Median",
                    "Mean",
                    "P95",
                    "P99",
                    "Maximum",
                    "IQR upper fence",
                    "Above fence",
                ],
                cost_rows,
            ),
            f"Currency interpretation: the file contains "
            f"{len(cost_info['by_currency'])} currency labels; "
            "a large numeric cost can reflect a different unit as well as an "
            "outlier. No exchange rates or conversion date are present in this "
            "dataset, so cross-currency cost comparisons cannot establish "
            "invalidity. Zero and unusually high amounts warrant source "
            "confirmation, not automatic deletion.",
            "",
            "5. FEATURE SUITABILITY (ALL ORIGINAL COLUMNS)",
            "-" * 100,
            "Recommendations are for a prospective rating prediction scenario; "
            "availability must be confirmed for the actual product use case.",
            feature_table,
            "",
            "6. VISUALIZATIONS",
            "-" * 100,
            *(f"outputs/graphs/{name}" for name in GRAPH_NAMES),
            "",
            "No cleaning, preprocessing, row removal, or model training was "
            "performed.",
            "",
        ]
    )


def save_votes_plot(
    frame: pd.DataFrame, correlations: VoteRelationship, path: Path
) -> None:
    rated = frame.loc[frame[TARGET].gt(0) & frame[VOTES].gt(0)]
    fig, axis = plt.subplots(figsize=(10, 6))
    axis.scatter(rated[VOTES], rated[TARGET], alpha=0.25, s=14)
    axis.set_xscale("log")
    axis.set_xlabel("Votes (log scale; positive votes only)")
    axis.set_ylabel("Aggregate rating (positive ratings only)")
    axis.set_title("Restaurant rating vs vote count")
    axis.text(
        0.02,
        0.98,
        f"Spearman r = {correlations['spearman_positive_target']:.3f}\n"
        f"n = {len(rated):,}",
        transform=axis.transAxes,
        ha="left",
        va="top",
        bbox={"facecolor": "white", "alpha": 0.85},
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_rating_label_plot(frame: pd.DataFrame, path: Path) -> None:
    target_values = sorted(frame[TARGET].dropna().unique())
    fig, axes = plt.subplots(2, 1, figsize=(13, 12))
    for axis, column in zip(axes, (RATING_TEXT, RATING_COLOR)):
        table = pd.crosstab(frame[column], frame[TARGET]).reindex(
            columns=target_values, fill_value=0
        )
        sns.heatmap(table, cmap="Blues", ax=axis, cbar_kws={"label": "Records"})
        axis.set_title(f"{column} by Aggregate rating")
        axis.set_xlabel("Aggregate rating")
        axis.set_ylabel(column)
    fig.suptitle("Rating descriptors are associated with the target", y=1.01)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_unicode_plot(unicode_info: UnicodeInfo, path: Path) -> None:
    counts = pd.Series(
        {
            column: details["cell_count"]
            for column, details in unicode_info["affected"].items()
        }
    ).sort_values()
    fig, axis = plt.subplots(figsize=(10, max(4, 0.55 * len(counts))))
    axis.barh(counts.index, counts.values, color="#b45f06")
    axis.set_xlabel("Records containing U+FFFD")
    axis.set_ylabel("Column")
    axis.set_title("Unicode replacement characters by column")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_cost_distribution(cost_info: CostInfo, path: Path) -> None:
    cost = cost_info["series"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    positive = cost.loc[cost.gt(0)]
    axes[0].hist(positive.map(math.log10), bins=50, color="#4472c4")
    axes[0].set_xlabel("log10(Average Cost for two), positive values")
    axes[0].set_ylabel("Record count")
    axes[0].set_title("Positive cost distribution")
    log_cost = cost.clip(lower=0).map(math.log1p)
    axes[1].hist(log_cost, bins=50, color="#70ad47")
    axes[1].set_xlabel("log(1 + Average Cost for two)")
    axes[1].set_ylabel("Record count")
    axes[1].set_title("Cost distribution including zero values")
    fig.suptitle("Cost distribution; original values are unchanged")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_cost_by_currency(frame: pd.DataFrame, path: Path) -> None:
    currencies = frame[CURRENCY].value_counts().index.tolist()
    count = len(currencies)
    columns = 3
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(15, 3.2 * rows), squeeze=False)
    for axis, currency in zip(axes.flat, currencies):
        values = frame.loc[frame[CURRENCY].eq(currency), COST]
        axis.boxplot(values, orientation="horizontal", showfliers=True)
        display_currency = str(currency).replace(
            REPLACEMENT_CHARACTER, "[replacement character]"
        )
        axis.set_title(f"{display_currency} (n={len(values):,})")
        axis.set_xlabel("Average Cost for two (native currency units)")
        axis.set_xscale("symlog", linthresh=1)
    for axis in axes.flat[count:]:
        axis.set_visible(False)
    fig.suptitle(
        "Cost spread within each currency; panels use native units, not converted values",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_top_cost_plot(frame: pd.DataFrame, path: Path) -> None:
    top = frame.nlargest(20, COST).sort_values(COST)
    labels = [
        f"{str(name)[:28]} | {currency}"
        for name, currency in zip(top["Restaurant Name"], top[CURRENCY])
    ]
    fig, axis = plt.subplots(figsize=(12, 9))
    axis.barh(labels, top[COST], color="#c0504d")
    axis.set_xscale("symlog", linthresh=1)
    axis.set_xlabel("Average Cost for two (log-like scale; native units)")
    axis.set_ylabel("Restaurant | currency")
    axis.set_title("Twenty largest recorded costs (currencies are not converted)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(dataset: Path, overwrite: bool = False) -> list[Path]:
    frame, raw_bytes = load_dataset(dataset)
    validate_schema(frame)
    source_hash = sha256(raw_bytes)
    target_info = analyze_target(frame)
    relationships = analyze_rating_labels(frame)
    unicode_info = analyze_unicode(frame, raw_bytes)
    cost_info = analyze_costs(frame)
    report = make_report(
        dataset,
        frame,
        raw_bytes,
        target_info,
        relationships,
        unicode_info,
        cost_info,
    )

    output_paths = [REPORT_PATH, *(GRAPH_DIR / name for name in GRAPH_NAMES)]
    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing investigation output(s): "
            + ", ".join(str(path) for path in existing)
        )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")
    save_votes_plot(frame, relationships["votes"], output_paths[1])
    save_rating_label_plot(frame, output_paths[2])
    save_unicode_plot(unicode_info, output_paths[3])
    save_cost_distribution(cost_info, output_paths[4])
    save_cost_by_currency(frame, output_paths[5])
    save_top_cost_plot(frame, output_paths[6])
    REPORT_PATH.write_text(report, encoding="utf-8")

    if sha256(dataset.read_bytes()) != source_hash:
        raise RuntimeError(f"Dataset file changed during investigation: {dataset}")
    print(f"Inspected {dataset.name}: {frame.shape[0]} rows x {frame.shape[1]} columns")
    print(f"Source SHA-256: {source_hash}")
    for output_path in output_paths:
        print(f"Created: {output_path}")
    return output_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="CSV to inspect (defaults to data/raw/Dataset .csv).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace this investigation's report and graphs if they already exist.",
    )
    args = parser.parse_args()
    dataset = args.dataset if args.dataset.is_absolute() else PROJECT_DIR / args.dataset
    try:
        run(dataset.resolve(), overwrite=args.overwrite)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Investigation failed: {error}\n")


if __name__ == "__main__":
    main()
