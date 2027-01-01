# Restaurant Dataset EDA Summary

## Dataset Verification

- Source inspected: `data/raw/Dataset .csv`
- Dimensions: 9,551 rows and 21 columns
- SHA-256: `A6DD60A62021BF7E227A7998EB242B40E11B1919C0EB7D4039B1893C541BF33D`
- The hash matches the approved Task 1 source hash.
- The raw CSV was not modified.

## Schema

The 21 columns are:

`Restaurant ID`, `Restaurant Name`, `Country Code`, `City`, `Address`, `Locality`, `Locality Verbose`, `Longitude`, `Latitude`, `Cuisines`, `Average Cost for two`, `Currency`, `Has Table booking`, `Has Online delivery`, `Is delivering now`, `Switch to order menu`, `Price range`, `Aggregate rating`, `Rating color`, `Rating text`, `Votes`.

There are 8 integer or floating-point columns and 13 string/object-style columns.

## Data Quality

- No exact duplicate rows were found.
- `Restaurant ID` is unique across all 9,551 rows.
- `Cuisines` has 9 missing values.
- `Switch to order menu` has only one value.
- 498 records have zero longitude and 498 records have zero latitude.
- 2,148 records have `Aggregate rating = 0.0`.
- 18 records have `Average Cost for two = 0`.

Missing cuisine values were not converted during EDA. Zero-valued coordinates were identified but not corrected or removed. Zero aggregate ratings were preserved and identified as unrated records.

## Cuisine Findings

- 6,148 rows contain comma-separated multiple cuisine values.
- Split cuisine tokens range from 1 to 8 per restaurant.
- The 15 most frequent cuisine tokens are:
  - North Indian: 3,960
  - Chinese: 2,735
  - Fast Food: 1,986
  - Mughlai: 995
  - Italian: 764
  - Bakery: 745
  - Continental: 736
  - Cafe: 703
  - Desserts: 653
  - South Indian: 636
  - Street Food: 562
  - American: 390
  - Pizza: 381
  - Mithai: 380
  - Burger: 251

## Price Range Findings

- Price range 1: 4,444 restaurants
- Price range 2: 3,113 restaurants
- Price range 3: 1,408 restaurants
- Price range 4: 586 restaurants

The ordinal `Price range` field is suitable for preference filtering. Raw `Average Cost for two` values should not be compared directly because the dataset contains 12 currencies and no currency conversion was performed.

## Location Findings

The most represented cities are New Delhi, Gurgaon, Noida, Faridabad, and Ghaziabad.

The top localities include Connaught Place, Rajouri Garden, Shahdara, Defence Colony, Malviya Nagar, Pitampura, and Mayur Vihar Phase 1.

The coordinate ranges are:

- Longitude: -157.948486 to 174.8320893
- Latitude: -41.330428 to 55.97698

Zero-coordinate records need special handling during any future location-based recommendations.

## Rating Findings

- 2,148 records are rated 0.0 and are described by the dataset as `Not rated`.
- Rated values range from 1.8 to 4.9.
- Rating-text counts:
  - Average: 3,737
  - Not rated: 2,148
  - Good: 2,100
  - Very Good: 1,079
  - Excellent: 301
  - Poor: 186

During EDA, 0.0 was preserved and not treated as a genuine customer rating.

## Availability Features

- Table booking: 1,158 Yes and 8,393 No
- Online delivery: 2,451 Yes and 7,100 No
- `Is delivering now` is available for filtering, but `Switch to order menu` is constant and provides no recommendation signal.

## Recommendation Relevance

Verified useful baseline features are:

- `Cuisines` for the primary cosine-similarity feature
- `Price range` for user price preferences
- `City` or `Locality` for location preferences
- Optional table booking and online delivery filters
- `Aggregate rating` only for secondary quality tie-breaking, excluding zero/unrated records

Potentially excluded or de-prioritized fields include restaurant identity fields, detailed address fields, target-derived rating text/color fields, raw cost values across mixed currencies, votes unless a policy is approved, and the constant switch-to-order-menu field.

No user interaction or user-ID fields are present, so collaborative filtering is not supported.

## Generated Outputs

The EDA charts are stored in `outputs/graphs/`.

- `cuisine_distribution_top15.png`
- `price_range_distribution.png`
- `city_distribution_top15.png`
- `aggregate_rating_distribution.png`
- `rating_text_distribution.png`
- `availability_distribution.png`
- `latitude_longitude_scatter.png`
