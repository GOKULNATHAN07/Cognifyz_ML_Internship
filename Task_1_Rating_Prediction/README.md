# Cognifyz ML Internship - Task 1: Restaurant Rating Prediction

## Project objective

This project predicts restaurant ratings using the Cognifyz restaurant dataset.
The intended target is `Aggregate rating`. The work through Stage 9 includes
dataset inspection, data-quality investigation, cleaning, preprocessing,
model training, evaluation, feature analysis, controlled model improvement,
and final documentation.

This repository section is an implementation project, not a claim of
real-world deployment performance. No model training is started from this
README; Stage 9 is documentation and audit only.

## Dataset

The original file is `data/raw/Dataset .csv`.

- Original SHA-256: `A6DD60A62021BF7E227A7998EB242B40E11B1919C0EB7D4039B1893C541BF33D`
- Original shape: 9,551 rows by 21 columns
- Cleaned shape: 9,551 rows by 21 columns
- Modelling shape: 7,403 rows by 13 columns

The 21 original columns are:

`Restaurant ID`, `Restaurant Name`, `Country Code`, `City`, `Address`,
`Locality`, `Locality Verbose`, `Longitude`, `Latitude`, `Cuisines`,
`Average Cost for two`, `Currency`, `Has Table booking`,
`Has Online delivery`, `Is delivering now`, `Switch to order menu`,
`Price range`, `Aggregate rating`, `Rating color`, `Rating text`, `Votes`.

## Data quality findings

- `Cuisines` has nine missing values.
- 428 text cells across seven text columns contain Unicode replacement
  characters. The original characters were not guessed or replaced.
- 2,148 rows have `Aggregate rating = 0`; all are labelled `Not rated`.
- Zero is treated as an unrated sentinel and those records are excluded only
  from the modelling dataset.
- `Average Cost for two` has 18 zero values and no negative values. The values
  remain in the data and mixed currencies are not converted.
- No exact duplicate rows were found.
- `Switch to order menu` is constant in the inspected dataset.

The full findings are in:

- `outputs/reports/dataset_inspection.txt`
- `outputs/reports/data_quality_decision_report.txt`
- `outputs/reports/data_cleaning_report.txt`

## Cleaning decisions

The original CSV is preserved unchanged. The cleaned dataset includes every
source record and fills only missing `Cuisines` values with `Unknown`.

The modelling dataset retains only positive `Aggregate rating` values and
excludes these approved model-input columns:

- `Restaurant ID`
- `Restaurant Name`
- `Address`
- `Locality Verbose`
- `Switch to order menu`
- `Rating text`
- `Rating color`
- `Votes`

`Aggregate rating` remains the target and is never a predictor.

## Predictors and target

The 12 predictors are:

`Country Code`, `City`, `Locality`, `Longitude`, `Latitude`, `Cuisines`,
`Average Cost for two`, `Currency`, `Has Table booking`,
`Has Online delivery`, `Is delivering now`, `Price range`.

The target is `Aggregate rating`.

## Leakage prevention

`Rating text` and `Rating color` are target-derived and excluded.
`Restaurant ID`, `Restaurant Name`, and `Address` are identity or
high-cardinality proxies and excluded. `Votes` is excluded because
prediction-time availability is unverified. `Switch to order menu` is excluded
because it is constant.

## Preprocessing methodology

`src/preprocessing.py` provides reusable, unfitted preprocessing factories:

- Numerical median imputation.
- StandardScaler for Linear Regression numerical features.
- Constant `"Unknown"` categorical imputation.
- OneHotEncoder for categorical features, including `Country Code`.
- Multi-label multi-hot cuisine encoding.
- No scaling for the Decision Tree numerical features.

Preprocessing is embedded in complete sklearn pipelines. Preprocessing must be
fit only on training rows and applied with `transform` to held-out rows.

## Split and algorithms

The modelling dataset was split once with:

- 80% training: 5,922 rows
- 20% testing: 1,481 rows
- `random_state=42`
- no train/test split was used for feature selection

Implemented models:

- Linear Regression
- Decision Tree Regressor
- Dummy Mean baseline
- Tuned Decision Tree candidate

## Model results

The actual held-out test results are:

| Model | MSE | RMSE | MAE | R2 |
|---|---:|---:|---:|---:|
| Linear Regression | 0.162963 | 0.403687 | 0.313824 | 0.473090 |
| Original Decision Tree | 0.255692 | 0.505660 | 0.385820 | 0.173268 |
| Tuned Decision Tree | 0.167049 | 0.408716 | 0.318506 | 0.459880 |
| Dummy Mean | 0.309297 | 0.556145 | 0.455175 | -0.000053 |

Linear Regression achieved the lowest held-out test RMSE and is the final
recommended model for this holdout. The tuned Decision Tree improved from the
original tree and approached Linear Regression but did not outperform it.

## Feature analysis

For the Decision Tree, impurity importance was extracted from 1,370 transformed
features and summarized by original predictor. The largest aggregated values
were for Longitude, Latitude, Cuisines, and Locality. Impurity importance is
biased and not causal.

For Linear Regression, 1,370 transformed coefficients were examined. Numeric
coefficients reflect standardized numeric units. One-hot coefficients are
conditional indicators relative to their encoded reference structure. Cuisine
coefficients represent individual cuisine tokens. Coefficients are not causal.

Ten-repeat permutation importance was calculated on original test columns using
negative RMSE. It is descriptive and was not used for predictor removal or
hyperparameter selection.

## Controlled Decision Tree tuning

The Stage 8 search used only the 5,922-row training partition:

- 5-fold cross-validation
- `neg_root_mean_squared_error`
- `random_state=42`
- `max_depth`: 4, 8, 12, None
- `min_samples_split`: 2, 10
- `min_samples_leaf`: 1, 5
- `max_features`: None, sqrt

Selected configuration:

- `max_depth=8`
- `min_samples_leaf=5`
- `min_samples_split=2`
- `max_features=None`

Best training-only cross-validation RMSE: `0.428179`.

The tuned tree reduced the train/test RMSE gap from `0.503605` to `0.023179`,
but the final test RMSE was still slightly higher than Linear Regression.

## Project structure

```text
Task_1_Rating_Prediction/
  data/
    raw/
    processed/
  src/
  notebooks/
  models/
  outputs/
    reports/
    graphs/
  requirements.txt
  README.md
```

Legacy top-level `graphs/` and `reports/` directories were not removed by the
Stage 9 audit. The active project outputs are under `outputs/graphs/` and
`outputs/reports/`.

## Environment setup

The project virtual environment is `Task_1_Rating_Prediction/.venv`.

From the workspace root in PowerShell:

```powershell
Set-Location .\Task_1_Rating_Prediction
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell activation is blocked for the current process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

This changes only the process execution policy. It does not change system-wide
security settings.

## Reproduce preprocessing and training

Run from the Task 1 project directory:

```powershell
python .\src\data_cleaning.py --overwrite
python .\src\model_training.py --overwrite
python .\src\model_improvement.py --overwrite
```

Do not use `--overwrite` unless intentionally replacing generated Stage 6,
Stage 7, or Stage 8 outputs.

Relevant notebooks:

- `notebooks/02_data_preprocessing.ipynb`
- `notebooks/03_model_training_evaluation.ipynb`

No Stage 9 notebook is required.

## Model artifacts

- `models/linear_regression_pipeline.joblib`: complete preprocessing and
  Linear Regression pipeline.
- `models/decision_tree_pipeline.joblib`: complete original Decision Tree
  pipeline.
- `models/dummy_mean_pipeline.joblib`: complete training-mean baseline.
- `models/decision_tree_tuned_candidate.joblib`: complete tuned Decision Tree
  candidate.

Each pipeline accepts raw predictor columns in the approved modelling dataset.

## Limitations

- The random holdout may not represent new cities or localities.
- Raw monetary amounts across currencies are not directly comparable.
- Status features may vary over time.
- Existing Unicode replacement characters cannot be recovered without an
  authoritative source.
- Impurity importance and conditional coefficients are not causal.
- All metrics depend on this dataset and the fixed holdout split.

## Stage 9 status

Stage 9 is documentation and audit only. It does not contain new model
experiments or tuned results. No ZIP packaging or Task 2/Task 4 work is included.
