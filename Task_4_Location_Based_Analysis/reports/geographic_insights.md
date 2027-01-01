# Stage 6 - Geographic Insights and Interpretation

## Input and Method

This analysis uses the approved Stage 5 `data/processed/restaurant_clusters.csv` labels as-is. It verifies all 9,052 Restaurant IDs and coordinate pairs against `restaurants_geo_valid.csv`, then joins ratings to those rows by Restaurant ID. It does not rerun or alter DBSCAN.

The Stage 5 configuration remains Haversine DBSCAN with `eps=1.0 km` and `min_samples=20`. Its 26 non-noise clusters and 1,835 noise records account for all 9,052 valid-coordinate records.

Rating availability is calculated only within the 9,052 clustered records. A restaurant is considered rated only when its joined `Aggregate rating` is greater than zero. This yields 7,188 rated and 1,864 unrated records in this clustered cohort. Of the 7,403 rated records in the full rated dataset, 215 do not belong to the valid-coordinate clustering cohort.

Cluster rating means are shown only when the cluster has at least **30 rated restaurants**. Counts and availability percentages remain available for groups below the threshold, but their means are suppressed. Noise is summarized separately and is not treated as an ordinary cluster for spatial ranking.

## City and Cluster Counts

Largest cities by restaurant count in the clustered dataset:

| City | Restaurants | Non-noise clusters represented | Noise records |
|---|---:|---:|---:|
| New Delhi | 5,240 | 18 | 197 |
| Gurgaon | 1,070 | 3 | 30 |
| Noida | 986 | 4 | 46 |
| Faridabad | 229 | 5 | 60 |
| Ghaziabad | 25 | 1 | 0 |

Largest DBSCAN clusters:

| Cluster label | Restaurants | Cities represented | Localities represented |
|---:|---:|---:|---:|
| 9 | 1,620 | 1 | 80 |
| 5 | 1,549 | 3 | 108 |
| 7 | 948 | 2 | 101 |
| 13 | 732 | 1 | 28 |
| 11 | 715 | 1 | 34 |
| 14 | 520 | 2 | 33 |

For example, cluster 5 spans records labeled New Delhi, Noida and Ghaziabad; cluster 7 includes Gurgaon and New Delhi. These are density-connected algorithmic groups, not administrative areas.

## Cities and Localities Across Clusters

Four cities have restaurants in more than one non-noise cluster:

- New Delhi: 18 clusters, 5,043 non-noise restaurants
- Faridabad: 5 clusters, 169 non-noise restaurants
- Noida: 4 clusters, 940 non-noise restaurants
- Gurgaon: 3 clusters, 1,040 non-noise restaurants

The locality analysis groups by both city and locality to avoid conflating identical locality strings in different cities. Nineteen city-locality pairs span multiple non-noise clusters. Examples include:

- Okhla Phase 1, New Delhi: 3 clusters, 7 restaurants
- Sector 62, Noida: 2 clusters, 70 restaurants
- Krishna Nagar, New Delhi: 2 clusters, 67 restaurants
- Shahdara, New Delhi: 2 clusters, 61 restaurants
- Jangpura, New Delhi: 2 clusters, 57 restaurants

Being represented across clusters may result from a locality's spatial extent, geocoding patterns or DBSCAN boundaries; it is not evidence of a formal boundary.

## Country-Code Distribution

The non-noise cluster records are all country code 1. The other country codes represented among the 9,052 valid coordinates are grouped as noise by this selected density configuration. Country code 1 has 8,156 valid-coordinate records in total: 7,217 non-noise records and 939 noise records. The remaining country codes account for 896 noise records.

Country codes are retained as numeric identifiers. No country names are inferred. This clustering pattern is consistent with the dataset's dominant country being spatially dense and most other country-code records being geographically separated, but noise does not imply inaccurate coordinates.

## Rating Availability and Cluster Ratings

Across the clustered cohort:

- Rated: 7,188 / 9,052 (**79.41%**)
- Unrated: 1,864 / 9,052 (**20.59%**)
- Non-noise clusters with at least 30 rated records: **17 of 26**
- The noise group has 1,618 rated and 217 unrated records (88.17% rating availability); this is reported as a separate noise cohort, not a DBSCAN cluster.

Among clusters meeting the 30-rated-record threshold, highest observed means include:

| Cluster | Rated count | Mean Aggregate rating |
|---:|---:|---:|
| 12 | 60 | 3.582 |
| 14 | 456 | 3.541 |
| 3 | 33 | 3.373 |
| 9 | 1,333 | 3.362 |
| 7 | 790 | 3.349 |

The lowest mean among threshold-qualified non-noise clusters is cluster 25: 2.966 across 38 rated records. These are descriptive differences only; no causal conclusions or statistical significance claims are made. Nine non-noise clusters have fewer than 30 rated records, so their cluster mean is intentionally blank.

## Noise and Sparse Clusters

There are 1,835 noise records (**20.27%** of valid-coordinate input). Noise counts are largest in New Delhi (197), Faridabad (60), Noida (46) and Gurgaon (30). The remaining noise spans less-represented cities and country codes.

For a transparent descriptive flag, a non-noise cluster with fewer than 100 restaurants is marked `Sparse_By_Count`. This identifies 18 clusters containing 815 restaurants. This is a count threshold, not a claim that coordinates are erroneous or that the locations have low real-world density. Cluster coordinate bounds and city/locality counts are included in the cluster summary table as descriptive geographic coverage measures.

## Generated Charts

- `insights_top_cities.png`
- `insights_cluster_sizes.png`
- `insights_cluster_ratings.png`
- `insights_noise_by_city.png`

## Generated Tables

- `city_counts.csv`
- `cluster_summary.csv`
- `cluster_rating_summary.csv`
- `city_cluster_distribution.csv`
- `locality_cluster_distribution.csv`
- `country_cluster_distribution.csv`
- `cities_across_clusters.csv`
- `localities_across_clusters.csv`
- `noise_by_city.csv`
- `noise_by_country_code.csv`

## Limitations

- DBSCAN clusters depend on the previously approved epsilon and minimum-sample settings; they were not changed here.
- Cluster IDs are arbitrary algorithm labels and have no ordinal meaning.
- Noise indicates failure to meet density rules, not incorrect coordinates.
- Clusters are not official neighbourhoods or administrative boundaries.
- Restaurant counts are not population-adjusted density.
- Ratings are observed attributes and this analysis does not infer that location causes rating differences.
- Rating means are descriptive and depend on rating availability; the 30-rated-record threshold does not guarantee representativeness.
- Country names are not present and have not been inferred from country codes.
- No cost comparison is included.
