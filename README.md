# ML project, team 26

KBTU MSc Machine Learning group project. Dataset: UCI Adult (Census Income), the target is income >50K.

Research question: how many pairwise interactions (ranked by XGBoost SHAP interaction values) does logistic regression need to get within 0.01 PR-AUC of a tuned XGBoost?

## Team

| Name | Role |
|---|---|
| Miras Shaltayev | Feature Engineer |
| Zhassulan Kainazarov | Modelling & Deployment Lead |
| Dias Lesbay | Report Lead |

## Files

- `data/raw/` - UCI Adult files
- `src/data.py` - data loading, train/test split and CV setup (the same split as in week 2), used by the week 3 notebook and later by the app
- `src/pairs.py` - `ShapPairs`, the Pipeline step that adds the top-k feature pairs ranked by XGBoost SHAP interaction values
- `team26_Week2_FeatureEngineering.ipynb` and `.pdf` - week 2
- `team26_Week3_Modelling.ipynb` and `.pdf` - week 3 (models, tuning, SHAP, research question)
- `team26_Week4_Results.ipynb` - week 4 check of the ablation, error analysis and SHAP
- `week4/` - week 4 report, slides, speeches, experiment script and results
- `models/` - fitted Pipelines from week 3 for the week 4 app: XGBoost, and the LR + SHAP pairs Pipeline (the grid picked k = 0, so it has no pairs, and C = 30)
- `app.py` - Streamlit app (week 4): a form with the 12 fields, the probability of >50K from XGBoost and from Logistic Regression, and a SHAP waterfall with one bar per original feature
- `src/predict.py` - prediction and SHAP explanation for one person, used by the app
- `backup/` - `app_backup.html` with screenshots of the app for the case the live app does not open, and the script that makes it
- `tests/` - unit tests for `src/predict.py` and app tests with Streamlit AppTest
- `requirements.txt` - package versions

## Setup

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyterlab
```

Run the notebooks from the repo root. The week 2 notebook reads `data/raw/` with relative paths. The week 3 notebook imports `src/` and writes `models/`.

scikit-learn has to be 1.8 or newer. We use `LogisticRegression(l1_ratio=1)` for L1, and older versions ignore `l1_ratio` without `penalty="elasticnet"`.

The files in `models/` were saved with the versions in `requirements.txt`. Load them with the same versions of scikit-learn and xgboost. `lr_shap_pairs.joblib` uses `ShapPairs` from `src/pairs.py`, so load it from the repo root (or with the repo root on the Python path).

## App

Live app: https://team26-income.streamlit.app/

Run it locally from the repo root:

```bash
streamlit run app.py
```

The app is deployed on Streamlit Community Cloud from a fork of this repository (branch `main`, main file `app.py`, Python 3.12 in the advanced settings). The fork is synced after each merge into `main`.

Tests (pytest is not in `requirements.txt`):

```bash
pip install pytest
python -m pytest tests
```

`backup/app_backup.html` has screenshots of the live app for the case it does not open. To make it again run `python backup/make_backup.py https://team26-income.streamlit.app/~/+/` (it needs `pip install playwright` and `playwright install chromium`).

## Split and CV

- 48,842 rows (adult.data + adult.test), 48,790 after removing duplicates
- test set: 20%, stratified, random_state=42
- CV: StratifiedKFold(5, shuffle=True, random_state=42)
- metric: PR-AUC (average_precision)

```python
from src.data import split, CV, SCORING

X_train, X_test, y_train, y_test = split()
```

Data: https://archive.ics.uci.edu/dataset/2/adult
