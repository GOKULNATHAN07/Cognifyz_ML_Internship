# Combined Project Integration Audit

## Scope and decision

This audit covers the selected Task 1, Task 2 and Task 4 folders at the
workspace root. It verifies task artifacts, raw-data hashes, dependency
declarations, available test results, notebook path behavior and a proposed
single-archive layout. Approved model logic, preprocessing, evaluation
results, DBSCAN settings/labels, raw datasets and analysis outputs were not
changed.

**Decision: ready for final packaging after approval.** No critical integration
blocker remains. The final ZIP was not created.

## 1. Workspace inventory and proposed structure

The current workspace root contains exactly the three selected task folders.
No similarly named empty Task 4 folder was present in the root scan. The
workspace contains the temporary integrity manifest created for this audit;
it will be removed before completion and is not a deliverable.

The recursive workspace scan found no ZIP files outside excluded
environment/cache directories at audit time. Any intermediate Task 2 ZIP,
including `Cognifyz_Task_2_Restaurant_Recommendation.zip` if present at
packaging time, must be excluded.

Proposed final archive layout:

```text
Cognifyz_ML_Internship/
  README.md
  reports/
    combined_integration_audit.md
  Task_1_Rating_Prediction/
  Task_2_Restaurant_Recommendation/
  Task_4_Location_Based_Analysis/
```

### Task artifact audit

| Task | Verified contents | Empty or scope-reserved locations |
|---|---|---|
| Task 1 | 8 Python source modules; 2 notebooks; 2 processed CSVs; 4 model artifacts; 19 graph PNGs; 8 output reports; README and requirements | Legacy top-level `graphs/` and `reports/` are empty; active outputs are under `outputs/` |
| Task 2 | 4 Python source modules; 3 notebooks; 3 processed files; 3 test modules; 12 graph PNGs; sample recommendations CSV; 4 reports; README and requirements | `models/` is empty; a trained model is not required |
| Task 4 | 4 Python source modules; 3 notebooks; 5 processed files; 4 test modules; 15 graphs; 5 clustering outputs; 10 summary tables; 3 reports; README and requirements | `models/` and `outputs/maps/` are empty by design; no model training or map output is in scope |

Generated files under each task's `outputs/` and Task 1 model files were
non-empty. No unexplained zero-byte output was found. Task 1 has no automated
test directory or test files. The similarly named Stage 5 and Stage 6 cluster
summary CSVs are in separate output folders and are different summary views.

Task 1 has a local `.venv` and a `.vscode/settings.json` pointing to the
task-local `.venv`; these are not portable runtime artifacts. The `.vscode`
setting is optional. The `.venv` and all generated cache/checkpoint directories
must be excluded from the archive.

## 2. Individual task integrity

### Task 1 - Rating Prediction

- README, requirements, source modules, preprocessing/model notebooks, raw and
  processed data, four model artifacts, graphs and reports are present.
- Both notebooks are present but currently have no saved execution counts or
  outputs. Their cells were not executed during this audit because doing so
  could regenerate approved Task 1 outputs.
- Eight source files passed Python syntax parsing. `--help` succeeded for the
  data-cleaning, model-training and model-improvement CLIs using the existing
  Task 1 environment.
- No automated Task 1 tests are supplied; no test-suite pass is claimed.
- Processed datasets are `cleaned_restaurants.csv` (9,551 x 21) and
  `modelling_dataset.csv` (7,403 x 13); Restaurant IDs are unique in both.
- The Task 1 README's setup command was made workspace-relative so it works
  after extraction. No model or result artifact was changed.

### Task 2 - Restaurant Recommendation

- README, requirements, four source modules, three notebooks, processed data,
  three test modules, graphs, recommendation output and reports are present.
- The documented command `python -m unittest discover -s tests -v` completed
  with **25 tests passing** from the Task 2 project root.
- The EDA notebook previously contained an absolute workspace path. Its
  dataset-loading cell now searches the current directory and its parents for
  `data/raw/Dataset .csv`; saved outputs were preserved. The notebook executed
  successfully from both the project root and `notebooks/`, with no error
  outputs.
- Processed data dimensions are `restaurants_processed.csv` (9,551 x 29) and
  `cuisine_features.csv` (9,551 x 146); IDs are unique/aligned.
- `reports/reproducibility_report.txt` retains the historical audit machine
  path and notes that the original validation used Task 1's local `.venv`.
  This is provenance only; it is not required for Task 2 execution. Use a
  Task 2-local environment when reproducing from the package.

### Task 4 - Location-Based Analysis

- README, requirements, four source modules, three notebooks, four test
  modules, raw/processed data, graphs, clustering outputs, summary tables and
  reports are present.
- Stage 7's documented complete suite result is **29 tests passing**; source
  and tests compiled successfully.
- Stage 7 executed all three notebooks from the documented project root with
  no error outputs. The notebook inventory in this audit found no saved error
  outputs.
- Processed dataset dimensions are: cleaned (9,551 x 23), geographic-valid
  (9,052 x 23), rated (7,403 x 23) and clustering output (9,052 x 8). IDs are
  unique.
- The approved clustering output accounts for all 9,052 geographic records:
  **26 non-noise clusters and 1,835 noise records**. The Stage 6 rated cohort
  contains **7,188 rated and 1,864 unrated** geographic records. Cluster
  rating means require at least 30 rated records.

## 3. Cross-task dataset integrity

Each task's `data/raw/Dataset .csv` was verified at 2,249,716 bytes and
9,551 rows by 21 columns. Each SHA-256 matches the expected value:

```text
A6DD60A62021BF7E227A7998EB242B40E11B1919C0EB7D4039B1893C541BF33D
```

The three raw copies are intentionally retained for independent task
execution. They were not modified.

## 4. Dependencies and execution

All three `requirements.txt` files are unpinned. Their shared runtime
dependencies are NumPy, pandas, Matplotlib and scikit-learn. Seaborn is listed
for Tasks 1 and 4; joblib is listed for Task 1. The audit environment was
Python 3.14.6. A separate Task 1 virtual environment reported compatible
current versions as well; no version constraints conflict across task
manifests.

Findings:

- Task 1 lists both `jupyter` and `notebook`, which overlap, but are functional.
- Task 2 does not list Jupyter even though it contains notebooks; install
  Jupyter separately for notebook execution.
- Task 4 documents installing `pytest` and Jupyter separately; its requirements
  file remains focused on runtime analysis libraries.
- `scipy` is directly imported in the workspace but is not explicitly listed;
  it is currently supplied transitively by scikit-learn. Explicit declaration
  would make that dependency more transparent in a future dependency-only
  update.
- No single shared requirements file is recommended: retain independent task
  manifests and use one fresh `.venv` per task. The root README documents the
  Windows commands and optional notebook/test tools.

Task 1 generated reports and Task 2's reproducibility report retain absolute
paths as historical machine/environment provenance. The Task 1 setup command
is now relative. No source module depends on the historical report paths. The
executable Task 2 notebook path issue has been corrected.

## 5. Notebook, test and source verification

- Task 1: 8 source files passed syntax parsing; three CLI help commands passed;
  no automated test suite exists.
- Task 2: 25/25 unit tests passed. The Task 2 EDA notebook executed from both
  supported working directories with no errors.
- Task 4: 29/29 tests and compilation passed in the Stage 7 audit. Its three
  notebooks were previously executed successfully with no error outputs.
- The saved notebook scan found no error outputs. Both Task 1 notebooks have
  no saved outputs; the Task 2 and Task 4 notebooks have saved outputs.
- All cells in the two Task 1 notebooks lack Jupyter cell IDs. `nbformat`
  emits a `MissingIDFieldWarning`; current notebook readers auto-normalize
  them, but future `nbformat` versions may reject them. They were left
  unchanged to avoid unrelated notebook edits.
- Task 2 and Task 4 test commands must be run from their respective task roots.

Jupyter emitted non-fatal Windows ZeroMQ/event-loop warnings during notebook
execution; execution completed successfully.

## 6. Proposed ZIP inclusion and exclusion

### Include

- One top-level `README.md`.
- `reports/combined_integration_audit.md`.
- The complete `Task_1_Rating_Prediction`, `Task_2_Restaurant_Recommendation`
  and `Task_4_Location_Based_Analysis` folders, including their independent
  READMEs, requirements, source, notebooks, tests (where provided), raw and
  processed data, reports, graphs, tables, outputs and Task 1 trained model
  files.
- The task-local `.vscode/settings.json` is optional project configuration;
  it points to the environment path users recreate locally.

Each task's raw CSV copy should be included: the copies are intentional and
hash-identical, and preserve independent execution. Task 2 and Task 4 empty
`models/` folders and Task 4's empty `outputs/maps/` folder contain no required
artifacts and need not be represented as empty ZIP entries.

### Exclude

- Every `.venv/` directory, including Task 1's existing environment.
- `__pycache__/`, `*.pyc`, `.pytest_cache/`, `.ipynb_checkpoints/`, editor
  caches, temporary files and the Stage 8 integrity scratch manifest.
- Any existing or future intermediate Task 2 ZIP, including
  `Cognifyz_Task_2_Restaurant_Recommendation.zip`, and any other ZIP files.
- No required source, notebook, data, report, graph, table or model artifact is
  proposed for exclusion.

## 7. Issues and resolutions

| Finding | Status |
|---|---|
| Task 2 EDA notebook used a machine-specific absolute dataset path | Resolved in the notebook's loading cell; outputs retained; execution verified from project root and `notebooks/` |
| Task 1 setup README used the audit workspace's absolute path | Resolved with a workspace-relative PowerShell command |
| Task 1 has no automated tests | No suite exists; syntax parsing and CLI help were verified and are not represented as a test-suite pass |
| Task 1 notebooks have no saved outputs and lack cell IDs | Non-blocking; execution could regenerate approved outputs, and cell-ID warning is documented for future notebook compatibility |
| Task 2 Jupyter is absent from its requirements file | Documented as an optional install in the top-level setup instructions |
| Task 4 test and notebook tools are not in runtime requirements | Already documented separately in Task 4 README and top-level setup instructions |
| Historical reports retain machine-specific paths | Left intact as provenance; no code depends on them |
| Workspace ZIP scan found no ZIP files at audit time | No archive was created; packaging plan explicitly excludes any intermediate ZIP if present later |
| Empty models/maps/legacy output directories | Expected or legacy; no required output is missing |

The only Task 1/Task 2 changes relative to the audit baseline are the Task 1
README setup-path correction and Task 2 notebook path correction. No raw data,
processed data, model files, evaluation results, analysis outputs or Task 4
files were changed.

## 8. Final readiness

**Ready for the next approved step: creation of one combined submission ZIP.**
The proposed package includes all three complete task folders and excludes
local environments, caches and intermediate archives. This report does not
authorize or perform ZIP creation.
