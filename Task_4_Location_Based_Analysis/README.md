# Cognifyz Internship - Task 4 Location-Based Analysis

## Objective and Scope

Task 4 prepares the restaurant dataset, explores geographic distributions, applies the approved DBSCAN geographic clustering, and summarizes geographic and rating patterns. It is descriptive analysis: restaurant counts are not population-adjusted density, clusters are not official administrative areas, and geographic patterns do not establish causation.

No currency conversion, predictive model training, or final packaging is performed in the current project.

## Dataset

The source is the Cognifyz restaurant dataset originally located at:

`Task_1_Rating_Prediction/data/raw/Dataset .csv`

The Task 4 working copy is `data/raw/Dataset .csv`. Its approved SHA-256 is:

`A6DD60A62021BF7E227A7998EB242B40E11B1919C0EB7D4039B1893C541BF33D`

The raw dataset has 9,551 rows and 21 columns. Stage 3 preserves all source rows in `restaurants_cleaned.csv`, including Restaurant IDs, and creates:

- `restaurants_geo_valid.csv`: records with numeric latitude and longitude, latitude in [-90, 90], longitude in [-180, 180], and neither coordinate zero. This contains 9,052 rows.
- `restaurants_rated.csv`: records with `Aggregate rating > 0`. A zero rating is treated as unrated.

The original raw dataset is retained unchanged. Costs remain in native currencies and are not compared across currencies. Rating Text, Rating Color and Votes are not predictive features.

## Project Structure

- `data/raw/` - original dataset copy
- `data/processed/` - cleaned, geographic-valid, rated and clustered datasets
- `src/` - preprocessing, EDA, DBSCAN clustering and geographic-insight modules
- `notebooks/` - executed EDA, clustering and interpretation notebooks
- `tests/` - Stage 3–6 tests
- `outputs/graphs/` - EDA and geographic insight charts
- `outputs/clustering/` - DBSCAN metrics, summaries and charts
- `outputs/tables/` - geographic insight summary tables
- `outputs/maps/` - reserved; no map outputs are produced in the approved stages
- `reports/` - EDA, geographic-insight and validation reports
- `models/` - reserved; no predictive model training is in scope

## Setup

Run commands from the Task 4 project root:

```powershell
cd Task_4_Location_Based_Analysis
python -m pip install -r requirements.txt
python -m pip install pytest jupyter
```

`requirements.txt` lists the runtime analysis libraries: pandas, NumPy, Matplotlib, Seaborn and scikit-learn. Pytest and Jupyter are installed separately for tests and notebook execution.

## Run the Stages

The scripts use paths relative to their own files and expect the project’s approved data files.

```powershell
python src/preprocessing.py
python src/eda.py
python src/clustering.py
python src/geographic_insights.py
```

The preprocessing script regenerates processed datasets from the Task 4 raw copy. The clustering script applies the approved Haversine DBSCAN configuration (`eps=1.0 km`, `min_samples=20`, Earth mean radius 6,371.0088 km). The geographic-insights script reads the approved cluster assignments and does not refit DBSCAN.

Run the complete test suite and compile source/tests with:

```powershell
python -m pytest -q tests
python -m compileall -q src tests
```

## Execute Notebooks

Execute from the project root so each notebook can locate `src/` and `data/`:

```powershell
jupyter nbconvert --to notebook --execute notebooks/01_location_based_eda.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/02_geographic_clustering.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/03_geographic_insights.ipynb --inplace
```

The clustering notebook reruns the same approved deterministic DBSCAN analysis and writes its corresponding outputs.

## Analysis Rules and Limitations

- EDA coordinate plots use only the 9,052 strictly valid records; `(0, 0)` and partial-zero coordinates are excluded.
- EDA city/locality rating summaries use rated records only and require at least 20 samples.
- Stage 5 DBSCAN uses haversine distance on radian coordinates. The selected parameters were investigated with a k-distance analysis and a limited candidate grid.
- Stage 6 joins Stage 5 labels to rated records by Restaurant ID. Cluster rating means are shown only with at least 30 rated records; unrated counts and rating availability are reported separately.
- DBSCAN noise means a record did not satisfy the density settings; it does not mean the coordinate is wrong.
- Clusters are algorithmic density groups, not official neighbourhoods or administrative boundaries.
- Country codes remain numeric; country names are not inferred.
- Dataset restaurant counts do not account for population or geographic area.
- Coordinates are range-validated, not independently verified.
- Rating and geographic associations are descriptive and do not imply causation.

See `reports/eda_summary.md`, `reports/geographic_insights.md` and `reports/final_validation_report.md` for results and audit details.
