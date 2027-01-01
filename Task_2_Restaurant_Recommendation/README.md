# Cognifyz Task 2: Restaurant Recommendation System

## Project Objective

Build a content-based restaurant recommendation system for the Cognifyz ML
Internship. The engine filters restaurants by supplied cuisine, price range,
city/locality, and optional service preferences, then ranks eligible results by
cosine similarity.

## Dataset Overview

- Raw project copy: `data/raw/Dataset .csv`
- Original source: `Task_1_Rating_Prediction/data/raw/Dataset .csv`
- Verified source SHA-256:
  `A6DD60A62021BF7E227A7998EB242B40E11B1919C0EB7D4039B1893C541BF33D`
- Dimensions: 9,551 restaurants and 21 source columns
- `Restaurant ID` is unique across the source.
- The source has 9 missing cuisine entries, multiple cuisines per field, and
  2,148 unrated records (`Aggregate rating = 0`).
- No user interaction history or explicit user-preference ground truth is
  present.

The raw dataset is retained unchanged. Raw `Average Cost for two` is not
compared across currencies.

## Project Structure

```text
Task_2_Restaurant_Recommendation/
  data/
    raw/                    # One approved raw dataset copy
    processed/              # Normalized restaurant table, cuisine matrix, metadata
  notebooks/                # EDA, recommendation demo, evaluation
  src/                      # Preprocessing, features, recommender, evaluation
  outputs/
    recommendations/        # Saved sample-profile results
    graphs/                 # EDA and proxy-evaluation plots
  reports/                  # EDA, evaluation, final, reproducibility reports
  models/                   # Empty; no trained model is required
  tests/                    # Automated preprocessing, recommender, evaluation tests
  requirements.txt
  README.md
```

## Technologies

- Python
- pandas and NumPy
- scikit-learn (`cosine_similarity`)
- Matplotlib
- Jupyter Notebook

Use the existing project environment where available. Dependencies are listed
in `requirements.txt`; installation is not performed by this project workflow.

## Data Preprocessing

`src/preprocessing.py` loads and validates the copied dataset, preserves
restaurant ID/name for identity and display, marks missing cuisine values as
`Unknown` in processed data, and keeps those missing values out of the cuisine
feature tokens. Cuisine tokens are comma-split, trimmed, and case-normalized.
City and locality are normalized separately. Price range values are validated
against 1–4, service values are canonicalized to Yes/No, zero or invalid
coordinates are marked unavailable for distance use, and unrated restaurants
remain in the catalogue with their rating unavailable for ranking.

`Rating text`, `Rating color`, and `Votes` are not recommendation features.
Address fields, raw costs across mixed currencies, names, and restaurant IDs are
also excluded from similarity.

## Feature Engineering

`src/feature_engineering.py` creates separate binary feature matrices:

- Multi-hot cuisine tokens (145 columns in the verified processed dataset)
- Categorical one-hot price-range indicators
- Optional categorical city indicators
- Optional categorical locality indicators

Service preferences remain filter attributes. Restaurant identifiers and names
remain available for display/alignment but do not enter similarity calculations.
Coordinates are not used in the current ranking design.

## Content-Based Recommendation Algorithm

`src/recommender.py` applies all supplied preferences as strict filters before
ranking. Filters are not automatically relaxed. Similarity is a weighted mean
of per-block cosine similarities for the supplied content preference blocks.
When no similarity preference is supplied, results are a default catalogue
fallback with similarity 0.000 and are not a preference-satisfaction result.

Approved initial weights:

| Similarity block | Weight |
|---|---:|
| Cuisine | 0.70 |
| Price range | 0.15 |
| City | 0.075 |
| Locality | 0.075 |

Weights are configurable and renormalized across supplied similarity blocks.
They are starting values, not optimized or independently validated. Positive
aggregate ratings are used only as a secondary tie-break; unrated records remain
eligible. Restaurant IDs prevent duplicate output rows. No collaborative
filtering or conventional trained model is implemented.

## Running Recommendations

From the project directory in PowerShell:

```powershell
python -c "from src.recommender import RecommendationEngine; engine = RecommendationEngine.from_files(); result = engine.recommend(cuisine='Italian', price_range=2, city='New Delhi', limit=5); print(result.recommendations)"
```

The executed sample-profile notebook is
`notebooks/02_recommendation_demo.ipynb`. A combined sample output is saved in
`outputs/recommendations/sample_recommendations.csv`.

## Running Tests

From the project directory:

```powershell
python -m unittest discover -s tests -v
```

## Evaluation Results

The verified proxy evaluation uses eight fixed profiles and requests five
recommendations for each. All supplied applicable cuisine, price, location,
table-booking, and delivery preferences matched 100% of returned results.
Across the sample lists, 38 unique restaurant IDs were recommended from 9,551
catalogue entries: 38 / 9,551 = 0.3979% coverage. Two restaurants appeared in
multiple profiles; no result list contained duplicate IDs.

These are deterministic proxy/filter checks, not user-satisfaction estimates.
The no-preference profile is a default ranking/fallback case and does not
contribute preference satisfaction. A similarity score of 1.000 indicates an
exact match across active feature blocks; it does not guarantee recommendation
quality. No ground-truth preference or interaction labels exist, so precision,
recall, NDCG, and real-world accuracy are not measured.

Details are in `reports/recommendation_evaluation.md` and the executed notebook
`notebooks/03_recommendation_evaluation.ipynb`.

## Limitations

- No user interaction history, explicit preference labels, or ground truth.
- Evaluation is proxy-based and cannot establish real-world satisfaction.
- Eight profiles cover only 0.3979% of the catalogue.
- The approved feature weights have not been optimized or validated.
- City/locality use exact normalized categorical matches; coordinates are not
  used in ranking.
- Currency-specific raw cost values are displayed only and are not compared.
- No trained model is needed: the engine is implemented in Python source and
  uses processed feature artifacts from `data/processed/`.
