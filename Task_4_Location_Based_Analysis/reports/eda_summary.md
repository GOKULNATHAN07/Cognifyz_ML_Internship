# Task 4 - Location-Based Exploratory Data Analysis

## Dataset Overview

The Stage 3 cleaned dataset contains 9,551 restaurant records and 23 columns. Restaurant IDs are unique. The strictly geographic-valid dataset contains 9,052 records. The rated-only dataset contains 7,403 records; 2,148 records with `Aggregate rating = 0` were excluded from rating analysis.

The source and copied raw datasets match the approved SHA-256:

`A6DD60A62021BF7E227A7998EB242B40E11B1919C0EB7D4039B1893C541BF33D`

## Country Distribution

The dataset contains 15 numeric country codes. It is strongly concentrated in country code 1:

| Country Code | Restaurant Count |
|---:|---:|
| 1 | 8,652 |
| 216 | 434 |
| 215 | 80 |
| 30 | 60 |
| 189 | 60 |
| 214 | 60 |

Country code 1 accounts for 90.59% of all records. The source does not provide a separate country-name field, so country codes should not be presented as country names without a verified external mapping.

## City Findings

The cleaned dataset contains 141 cities. The largest city distributions are:

| City | Restaurant Count |
|---|---:|
| New Delhi | 5,473 |
| Gurgaon | 1,118 |
| Noida | 1,080 |
| Faridabad | 251 |
| Ghaziabad | 25 |
| Ahmedabad | 21 |
| Amritsar | 21 |
| Bhubaneshwar | 21 |
| Guwahati | 21 |
| Lucknow | 21 |

New Delhi, Gurgaon and Noida dominate the restaurant count. These findings describe the dataset and must not be interpreted as population-adjusted city density.

## Locality Findings

The dataset contains 1,208 distinct localities. The largest locality values are:

| Locality | City | Restaurant Count |
|---|---|---:|
| Connaught Place | New Delhi | 122 |
| Rajouri Garden | New Delhi | 99 |
| Shahdara | New Delhi | 87 |
| Defence Colony | New Delhi | 86 |
| Pitampura | New Delhi | 85 |
| Malviya Nagar | New Delhi | 84 |
| Mayur Vihar Phase 1 | New Delhi | 84 |

Some localities repeat across city or verbose-locality labels. Counts therefore reflect dataset naming and grouping rather than official administrative boundaries.

## Coordinate Quality

The geographic-valid dataset contains 9,052 records. Invalid rows include:

- 497 exact `(0, 0)` records
- 2 partial-zero records
- 499 invalid-coordinate records in total

All geographic charts use the strict geographic-valid dataset. Valid latitude values range from -41.330428 to 55.976980. Valid longitude values range from -157.948486 to 174.832089.

The valid range is broad and includes non-Indian international locations, but no coordinate accuracy verification is possible from this dataset alone.

## Rating Distribution

The rated-only dataset contains 7,403 records. Descriptive statistics are:

| Statistic | Value |
|---|---:|
| Mean | 3.440 |
| Median | 3.400 |
| Minimum | 1.800 |
| Maximum | 4.900 |

Aggregate rating zero was not included. The visual distribution is based only on ratings greater than zero.

## Location-Wise Rating Analysis

City and locality averages require at least 20 rated restaurant records.

The highest-average cities with at least 20 rated records include London, Orlando, Rest of Hawaii, Tampa Bay and Bangalore. All have exactly 20 to 21 records at the top of the threshold-filtered output.

The highest-average qualifying localities include Athens, Cyber Hub, Hauz Khas Village and DLF Mall of India. Connaught Place has 119 rated records and an average rating of approximately 3.780.

These location comparisons are descriptive. Many qualifying locations have only 20 rated records and the results should not be treated as statistically stable rankings.

## Currency-Separate Cost Findings

Costs are reported separately for each currency. No currency conversion or cross-currency comparison was performed.

The 12 observed native-currency groups include:

| Currency | Restaurant Count | Average Cost for Two |
|---|---:|---:|
| Botswana Pula(P) | 22 | 1,606.82 |
| Brazilian Real(R$) | 60 | 134.67 |
| Dollar($) | 482 | 31.51 |
| Emirati Diram(AED) | 60 | 166.42 |
| Indian Rupees(Rs.) | 8,652 | 623.37 |
| Indonesian Rupiah(IDR) | 21 | 281,190.48 |
| NewZealand($) | 40 | 69.75 |
| Qatari Rial(QR) | 20 | 223.75 |
| Rand(R) | 60 | 419.73 |
| Sri Lankan Rupee(LKR) | 20 | 2,375.00 |
| Turkish Lira(TL) | 34 | 84.85 |

The source shows encoding artifacts in the Pounds currency label. The original label is preserved rather than manually corrected.

## Key Visual Observations

- Restaurant counts are heavily concentrated by country code, city and a smaller set of localities.
- Valid geographic coordinates concentrate heavily near 28 degrees latitude and 77 degrees longitude, reflecting the Indian subset.
- The geographic scatter and hexbin show dense regions that are dataset-specific, not population-adjusted density.
- The rated aggregate-rating distribution is concentrated around the 3.0 to 4.0 range.
- Currency cost distributions should only be interpreted within their native currency.

## Graph Outputs

- `country_distribution.png`
- `top_15_cities.png`
- `top_15_localities.png`
- `geographic_scatter.png`
- `latitude_distribution.png`
- `longitude_distribution.png`
- `rating_distribution.png`
- `city_average_ratings.png`
- `locality_average_ratings.png`
- `currency_cost_analysis.png`
- `restaurant_density_hexbin.png`

## Limitations and Data Quality Warnings

- Country code names are not available directly.
- Currency labels contain encoding artifacts for at least one value.
- Coordinates were checked only for validity and not independently verified.
- `(0, 0)` and partial-zero coordinates were excluded.
- Aggregate rating zero is unrated and was excluded from rating calculations.
- Rating Text, Rating Color and Votes are not used as predictive features.
- Cost values are in multiple currencies and must not be compared directly.
- Restaurant count does not imply population-adjusted density.
- City and locality averages are sensitive to small sample counts.
- The dataset is heavily concentrated, limiting broad geographic conclusions.
