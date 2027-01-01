# Cognifyz Machine Learning Internship

This workspace contains three independently runnable projects selected for the
internship submission:

1. **Task 1 - Rating Prediction:** prepares restaurant data and evaluates
   regression models for `Aggregate rating`.
2. **Task 2 - Restaurant Recommendation:** builds a content-based restaurant
   recommender using cuisine, price range and optional location/service filters.
3. **Task 4 - Location-Based Analysis:** analyzes restaurant geography and
   interprets the approved Haversine DBSCAN clusters.

Each task retains its own source, data copy, dependencies, notebooks, reports
and outputs. The projects are not combined into one runtime or model.

## Workspace structure

```text
README.md
reports/
  combined_integration_audit.md
Task_1_Rating_Prediction/
  data/  src/  notebooks/  models/  outputs/
  README.md  requirements.txt
Task_2_Restaurant_Recommendation/
  data/  src/  tests/  notebooks/  outputs/  reports/
  README.md  requirements.txt
Task_4_Location_Based_Analysis/
  data/  src/  tests/  notebooks/  outputs/  reports/
  README.md  requirements.txt
```

Each project has its own unchanged raw CSV copy at
`data/raw/Dataset .csv`. All three copies have 9,551 rows and 21 columns, are
2,249,716 bytes, and match the verified SHA-256:

```text
A6DD60A62021BF7E227A7998EB242B40E11B1919C0EB7D4039B1893C541BF33D
```

## Windows setup

Use an independent virtual environment in each task folder. The requirements
files are unpinned and task-specific; the audit environment used Python 3.14.6.
The existing local `.venv` is not part of the proposed submission package.

From the workspace root, create and activate the environment for the task you
want to run, then install that task's dependencies:

```powershell
Set-Location .\Task_1_Rating_Prediction
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\requirements.txt
```

Repeat with `Task_2_Restaurant_Recommendation` or
`Task_4_Location_Based_Analysis` in `Set-Location`. For notebook execution,
install Jupyter in Task 2; Task 1 already lists Jupyter; Task 4's README
documents installing Jupyter separately. Task 4 tests use pytest, which is also
installed separately:

```powershell
python -m pip install jupyter
# Task 4 only:
python -m pip install pytest
```

If PowerShell blocks environment activation, Task 1's README documents a
process-scoped execution-policy option. Alternatively, invoke
`.venv\Scripts\python.exe` directly without activating.

## Run each project

Run commands from the corresponding task directory.

### Task 1

The approved source commands regenerate outputs only when explicitly passed
`--overwrite`; review the Task 1 README before doing so. The project includes
two notebooks for data preprocessing and model training/evaluation. They
currently have no saved cell outputs. There is no automated Task 1 test suite.

### Task 2

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

The three notebooks cover EDA, a recommendation demonstration and proxy
evaluation. The Task 2 EDA notebook locates its dataset relative to the current
directory or its parents, so it can be run from the project root or
`notebooks\`.

### Task 4

Run the full tests and compile source/tests:

```powershell
python -m pytest -q tests
python -m compileall -q src tests
```

The three notebooks cover EDA, DBSCAN clustering and geographic insights.
Task 4's README documents notebook execution and the associated output
regeneration behavior.

To execute an individual notebook after changing into its task folder:

```powershell
jupyter nbconvert --to notebook --execute .\notebooks\<notebook-name>.ipynb --inplace
```

`--inplace` replaces that notebook's saved outputs. Use it only when
intentionally rerunning and updating notebook results.

## Approved results and interpretation

- **Task 1:** the cleaned dataset retains all 9,551 rows; the approved
  modelling dataset contains 7,403 rated rows. Linear Regression has the
  lowest reported held-out RMSE (0.403687); the result is specific to the
  documented split and data.
- **Task 2:** the content-based recommender uses strict supplied filters and
  cosine similarity; the eight-profile evaluation is a proxy check, not a
  measure of real user satisfaction. No trained model is required.
- **Task 4:** 9,052 records meet the strict geographic-validity rules.
  Approved DBSCAN results contain 26 non-noise clusters and 1,835 noise
  records (`eps=1.0 km`, `min_samples=20`). Cluster labels are algorithmic,
  noise does not imply incorrect coordinates, and restaurant counts are not
  population-adjusted density.

Across projects, zero aggregate ratings are treated as unrated where relevant.
Costs are not compared across currencies. Geographic patterns and rating
associations are descriptive and do not establish causation; country names
are not inferred from codes. See each task README and report for methodology,
results and further limitations.

## Dependency and reproducibility notes

There is no shared `requirements.txt`: each task has an independent setup.
Requirements are unpinned. Task 2 needs Jupyter for notebooks, and Task 4 needs
Jupyter and pytest for notebooks/tests; those optional tools are documented
separately rather than added to the runtime manifests. Use Python 3.14.6 to
match the audited environment most closely, and consult the task-specific
README files for project commands and details.

The proposed final submission is one archive containing this README, the
combined integration audit report and all three complete task folders. No
archive was created during the integration audit.
