# Restaurant Recommendation Evaluation Report

## Scope and Implementation Verification

Stage 7 evaluates the existing content-based recommendation implementation without changing its approved design or initial feature weights.

Inspected implementation files:

- `src/recommender.py`
- `src/preprocessing.py`
- `src/feature_engineering.py`
- `tests/test_preprocessing.py`
- `tests/test_recommender.py`
- `notebooks/02_recommendation_demo.ipynb`

The implementation applies strict preferences before cosine ranking and preserves restaurant IDs for deduplication. Initial weights remain:

- Cuisine: 0.70
- Price range: 0.15
- City: 0.075
- Locality: 0.075

No weight optimization or design change was performed.

## Test Verification

- Existing and new tests: **25 passed**
- Existing tests retained:
  - 7 preprocessing tests
  - 10 recommender tests
- New evaluation tests: **8 passed**

No Task 1 files or the raw Task 2 dataset were modified.

## Evaluation Profiles

Eight profiles were evaluated:

1. Italian cuisine, price range 2, New Delhi
2. North Indian cuisine, price range 3
3. Chinese cuisine, price range 1, Gurgaon
4. Japanese cuisine, price range 4, no location preference
5. Price range 2, online delivery Yes
6. No preferences
7. Locality Connaught Place, table booking Yes
8. New Delhi, table booking Yes, online delivery No

All eight profiles requested five recommendations. P6 has no preference fields, so it is a default ranking/fallback case and is not included in preference-satisfaction rates. Additional edge cases were run separately from the eight-profile evaluation.

## Preference Satisfaction

The following metrics calculate 100% only for profile/list combinations where the corresponding preference was supplied.

| Preference profile | Cuisine | Price | City | Locality | Table booking | Online delivery |
|---|---:|---:|---:|---:|---:|---:|
| P1 Italian, price 2, New Delhi | 100% | 100% | 100% | - | - | - |
| P2 North Indian, price 3 | 100% | 100% | - | - | - | - |
| P3 Chinese, price 1, Gurgaon | 100% | 100% | 100% | - | - | - |
| P4 Japanese, price 4 | 100% | 100% | - | - | - | - |
| P5 price 2, delivery Yes | - | 100% | - | - | - | 100% |
| P6 no preferences (fallback) | N/A | N/A | N/A | N/A | N/A | N/A |
| P7 Connaught Place, booking Yes | - | - | - | 100% | 100% | - |
| P8 New Delhi, booking Yes, delivery No | - | - | 100% | - | 100% | 100% |

These are filter-satisfaction observations, not estimates of user satisfaction.

## Catalogue Coverage

Across the eight sample profiles:

- Catalogue restaurants: 9,551
- Unique recommended restaurant IDs: 38
- Catalogue coverage: 38 / 9551 = approximately **0.3979%**
- Restaurants never recommended: 9,513
- Restaurants repeated across profiles: 2
- Duplicate IDs within an individual result list: 0

Repeated restaurants:

- Restaurant ID 18420456, Band Baaja Baaraat: 2 profiles
- Restaurant ID 18357940, Zabardast Indian Kitchen: 2 profiles

The narrow observed coverage reflects the intentionally small set of eight sample profiles and strict preference filters.

## Diversity

Each of the eight result lists contained 5 unique restaurant IDs.

Observed per-profile diversity:

| Profile | Unique cuisines | Unique cities |
|---|---:|---:|
| P1 Italian, price 2, New Delhi | 3 | 1 |
| P2 North Indian, price 3 | 1 | 2 |
| P3 Chinese, price 1, Gurgaon | 1 | 1 |
| P4 Japanese, price 4 | 2 | 5 |
| P5 price 2, delivery Yes | 13 | 5 |
| P6 no preferences | 6 | 4 |
| P7 Connaught Place, booking Yes | 10 | 1 |
| P8 New Delhi, booking Yes, delivery No | 10 | 1 |

No individual list contained duplicate restaurant IDs.

## Similarity-Score Analysis

- P1 Italian: mean 0.822681, range 0.778351–1.000000
- P2 North Indian: all five scores 1.000000
- P3 Chinese: all five scores 1.000000
- P4 Japanese: mean 0.951759, range 0.758794–1.000000
- P5 price/delivery: all five scores 1.000000
- P6 no preferences: all five scores 0.000000
- P7 locality/booking: all five scores 1.000000
- P8 city/booking/delivery: all five scores 1.000000

Identical score 1.000 values occur because the active similarity features are exact/equivalent representations for the returned restaurants.

Examples:

- P2, P3, P4, P7, and P8 have exact matches in all active cosine blocks.
- P5 uses price range as its only active similarity block, so every eligible restaurant has the same exact price-range vector and score 1.000.
- P6 supplies no similarity preferences, so every restaurant receives the normalized zero similarity score.
- P1 perfect-match rows satisfy the exact Italian cuisine, price-2, and New Delhi city vectors.

This explains identical scores; it does not indicate independently measured recommendation quality.

The no-preference case is a deterministic catalogue fallback sorted by the secondary rating tie-break (then Restaurant ID); its zero similarity scores are not preference scores.

## Stability and Edge Cases

All edge-case checks passed:

- Identical preferences produced identical ordered results.
- Missing preferences returned the first 10 catalogue results with zero similarity.
- Unsupported cuisine produced no matches and retained the strict no-match message.
- Invalid price range 99 raised a validation error.
- Unknown city and locality produced no matches without relaxation.
- Whitespace-only cuisine/location preferences matched the no-preference behavior.
- A request for 9,651 results under price 4 returned only the 586 eligible records.
- No matching restaurants produced an explicit no-match result.

## Generated Artifacts

New files:

- `src/evaluation.py`
- `tests/test_evaluation.py`
- `notebooks/03_recommendation_evaluation.ipynb`
- `reports/recommendation_evaluation.md`

Generated graph files:

- `outputs/graphs/preference_satisfaction_rates.png`
- `outputs/graphs/recommendations_per_profile.png`
- `outputs/graphs/recommendation_diversity.png`
- `outputs/graphs/similarity_score_distributions.png`
- `outputs/graphs/repeated_recommendations_top10.png`

## Limitations

- No ground-truth user preference or interaction data exists.
- Precision, recall, and NDCG are not calculated.
- Coverage is dependent on the deliberately limited sample profile set.
- Filter satisfaction is not the same as real-world user satisfaction.
- Rating values are a tie-breaker, not a ground-truth relevance label.
- Initial weights remain starting values and were not optimized.
- Location ranking uses normalized city/locality categorical matches, not coordinates.
- Repeated popularity across these sample profiles should not be interpreted as broad catalogue relevance.

## Recommended Next Stage

No further implementation or package is recommended until the evaluation report is reviewed. A future stage can add approved ground-truth/interaction data or a clearly justified held-out proxy strategy, but it should not claim real-world accuracy or automatically change the approved weights.
