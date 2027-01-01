# Task 4 - Stage 7 Final Validation Report

## Audit Scope

This audit covered the Task 4 project tree, source modules, tests, three notebooks, reports, processed datasets and generated outputs. No Task 1 or Task 2 files were written. No ZIP file or integration package was created.

## 1. Folder and File Audit

The Task 4 project is organized into `data/raw`, `data/processed`, `src`, `tests`, `notebooks`, `outputs/graphs`, `outputs/maps`, `outputs/clustering`, `outputs/tables`, `reports` and `models`.

| Category | Audit result |
|---|---|
| Raw data | One Task 4 source copy, 2,249,716 bytes |
| Processed data | Cleaned, geographic-valid, rated and restaurant-cluster CSVs |
| Python source | `preprocessing.py`, `eda.py`, `clustering.py`, `geographic_insights.py` |
| Tests | Four Stage 3–6 test modules |
| Notebooks | Three EDA, clustering and interpretation notebooks |
| Graph outputs | 15 EDA/insight PNGs and 3 clustering PNGs |
| Tables | 10 Stage 6 CSV tables, plus the Stage 5 cluster summary |
| Reports | EDA, geographic insights and this validation report |
| README/dependencies | Present |
| Models/maps | Directories are empty; model training and map generation were not in approved scope |

No empty output files were found. `.pytest_cache` and Python `__pycache__` entries are generated tool caches; they were not removed. The similarly named Stage 5 `cluster_summary.csv` and Stage 6 `outputs/tables/cluster_summary.csv` are in distinct directories and contain different summary views, not duplicate output files.

## 2. Source-Code Review

- Project paths in Python modules are derived from `Path(__file__)`; notebook setup now resolves the project root from either the project root or its `notebooks/` directory.
- Preprocessing validates the expected dataset hash, required columns and unique Restaurant IDs, preserves source rows, and applies the stated coordinate/rating rules.
- EDA reads the Stage 3 processed datasets, excludes zero/invalid coordinates from geographic plots, uses rated-only data for rating means and keeps currency groups separate.
- Clustering uses the Stage 3 geographic-valid dataset, Haversine distance and the approved `eps=1.0 km`, `min_samples=20` settings. Its labels were not changed during this audit.
- Geographic insights validates the Stage 5 IDs and coordinate pairs, then joins rated records by Restaurant ID. It does not refit DBSCAN. Cluster rating means use only positive ratings and suppress means below the 30-rated-record threshold.
- Input and output checks are present for dataset shapes, coordinate validity, unique IDs, cluster-label accounting and non-empty graph outputs.
- Fixed expected row counts and the source hash are dataset-specific guards for this approved dataset snapshot.

No critical source-code defect was identified. No analysis calculations, preprocessing rules or clustering settings were changed.

## 3. Notebook Validation

All three notebooks were executed from the documented Task 4 project root and have saved outputs:

| Notebook | Executed code cells | Error outputs |
|---|---:|---:|
| `01_location_based_eda.ipynb` | 10/10 | 0 |
| `02_geographic_clustering.ipynb` | 7/7 | 0 |
| `03_geographic_insights.ipynb` | 7/7 | 0 |

The initial audit identified absolute machine-specific paths in the notebook setup cells. These setup cells now resolve the project root relative to the execution working directory; analysis cells and results were preserved. Re-execution produced no errors. Protected processed-data and output file contents remained unchanged across the final repeat execution and test run.

## 4. Test and Compilation Results

Command:

```text
python -m pytest -q tests
```

Result: **29 passed**.

Command:

```text
python -m compileall -q src tests
```

Result: **Passed**.

## 5. Dataset Integrity Results

Raw Task 4 copy:

- Size: **2,249,716 bytes**
- SHA-256: `A6DD60A62021BF7E227A7998EB242B40E11B1919C0EB7D4039B1893C541BF33D`
- Expected hash match: **Yes**

Processed dataset dimensions and Restaurant ID uniqueness:

| Dataset | Rows | Columns | IDs unique |
|---|---:|---:|---|
| `restaurants_cleaned.csv` | 9,551 | 23 | Yes |
| `restaurants_geo_valid.csv` | 9,052 | 23 | Yes |
| `restaurants_rated.csv` | 7,403 | 23 | Yes |
| `restaurant_clusters.csv` | 9,052 | 8 | Yes |

The clustering output contains no zero, missing or out-of-range coordinates. All 9,052 records are accounted for: **26 non-noise clusters and 1,835 noise records**.

Within those 9,052 clustered records, rating availability is **7,188 rated** and **1,864 unrated**. These cohort counts agree with the Stage 6 tables and report.

## 6. Output Verification

- All **30 files** under `outputs/` are non-empty.
- Stage 4/6 graphs: 15 PNGs.
- Stage 5 clustering outputs: cluster summary CSV, metrics JSON and 3 PNGs.
- Stage 6 summary tables: 10 CSVs.
- Repeated notebook execution and test checks produced no protected data/output content changes.

## 7. Documentation Review

The original README described only Stage 3 and inaccurately called later notebooks and outputs planned. It has been updated to document the complete approved Stage 3–6 scope, data-cleaning and geographic validity rules, EDA and rating methodology, DBSCAN configuration, limitations, installation, script commands, notebook execution and tests.

The EDA and geographic-insights reports were reviewed. Their claims align with generated tables and metrics. The reports correctly avoid population-adjusted density claims, causal claims, country-name inference, cross-currency cost comparisons, official-boundary interpretations and treating noise as erroneous data.

## 8. Issues Found and Status

| Issue | Status |
|---|---|
| README was outdated and incomplete | **Resolved** by updating README |
| Notebook setup used an absolute local path | **Resolved** with project-root discovery; all notebooks re-executed |
| Empty `models/` and `outputs/maps/` directories | **Expected/not applicable**; no model training or map creation is in approved scope |
| `.pytest_cache` and `__pycache__` files exist | **Benign generated caches**; retained, not deleted |
| Jupyter emitted Windows event-loop/TCP warnings during execution | **Environment warnings only**; notebooks completed successfully with no error outputs |
| Source city/currency text has encoding artifacts | **Known data limitation**; labels are not rewritten in source data |

No critical issues remain. No Task 1 or Task 2 paths were written during this audit. No raw dataset, approved clustering labels, or Stage 3–6 analysis calculations were changed.

## 9. Final Readiness Decision

**Task 4 is ready for the next approved integration step.**

This decision is limited to the inspected Task 4 project and does not authorize ZIP creation or combined-project packaging. No packaging was started.
