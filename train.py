"""Rebuild and save the Assignment 1 model.

Reproduces the A1 final model (tuned Ridge on the 13 launch-week features),
checks it against the test set, and saves:
  models/steam_revenue_ridge_model.pkl   the full pipeline (raw inputs -> log revenue)
  models/model_metadata.json             metrics, alpha, training ranges, versions

Run from the project root:  python train.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from app.features import GENRES, INPUT_FEATURES, NUMERIC_FEATURES, prepare

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "steam_game_hits.csv"
MODEL_PATH = ROOT / "models" / "steam_revenue_ridge_model.pkl"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and check the columns we need are there."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    missing = set(INPUT_FEATURES + ["revenue_musd", "hit"]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return df


def split(df: pd.DataFrame):
    """Same 80/20 split as A1: stratified on hit, seed 42."""
    train_set, test_set = train_test_split(df, test_size=0.2, stratify=df["hit"], random_state=RANDOM_STATE)
    X_train, y_train = train_set[INPUT_FEATURES], np.log(train_set["revenue_musd"])
    X_test, y_test = test_set[INPUT_FEATURES], np.log(test_set["revenue_musd"])
    return X_train, X_test, y_train, y_test


def make_preprocessor(X_prepared: pd.DataFrame) -> ColumnTransformer:
    """Impute + scale every numeric column, one-hot encode genre (A1 section 5.1)."""
    numeric_cols = [c for c in X_prepared.columns if c != "genre"]
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["genre"]),
    ])


def tune_ridge(X_train: pd.DataFrame, y_train: pd.Series) -> GridSearchCV:
    """Grid search over alpha with 5-fold CV, same grid as A1 section 8."""
    X_prep = prepare(X_train)
    ridge_pipe = Pipeline([("prep", make_preprocessor(X_prep)), ("ridge", Ridge())])
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(ridge_pipe, {"ridge__alpha": np.logspace(-3, 3, 13)},
                        cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    grid.fit(X_prep, y_train)
    return grid


def build_and_save(verbose: bool = True) -> dict:
    """Full training run. Returns the metadata dict."""
    df = load_data()
    X_train, X_test, y_train, y_test = split(df)
    grid = tune_ridge(X_train, y_train)

    # one object that goes straight from the raw 13 inputs to log(revenue)
    full_model = make_pipeline(FunctionTransformer(prepare), grid.best_estimator_)

    pred_log = full_model.predict(X_test)
    ratio = np.exp(pred_log) / np.exp(y_test)
    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_type": "Ridge regression (tuned), target = log(revenue in USD millions)",
        "best_alpha": float(grid.best_params_["ridge__alpha"]),
        "cv_rmse_log": round(float(-grid.best_score_), 4),
        "test_rmse_log": round(float(root_mean_squared_error(y_test, pred_log)), 4),
        "test_r2_log": round(float(r2_score(y_test, pred_log)), 4),
        "test_within_2x_pct": round(float(np.mean((ratio > 0.5) & (ratio < 2)) * 100), 1),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "input_features": INPUT_FEATURES,
        "genres": GENRES,
        # used by the API to warn when an input is outside what the model has seen
        "training_ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in NUMERIC_FEATURES},
        "versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(full_model, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    if verbose:
        print(f"best alpha: {metadata['best_alpha']}")
        print(f"CV RMSE (log): {metadata['cv_rmse_log']}   test RMSE (log): {metadata['test_rmse_log']}   "
              f"test R2: {metadata['test_r2_log']}   within 2x: {metadata['test_within_2x_pct']}%")
        print(f"saved {MODEL_PATH.relative_to(ROOT)} and {METADATA_PATH.relative_to(ROOT)}")
    return metadata


if __name__ == "__main__":
    build_and_save()
