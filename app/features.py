"""Feature definitions and the prepare() step from Assignment 1.

This lives in its own module so the saved model can be loaded anywhere.
The pickled pipeline stores a reference to app.features.prepare, so as long
as this file is importable, joblib.load() works without redefining anything.
"""

import numpy as np
import pandas as pd

# The 13 launch-week inputs the model uses (same as the A1 main model)
GENRES = [
    "Action", "Adventure", "Horror", "Platformer", "Puzzle", "RPG",
    "Racing", "Shooter", "Simulation", "Sports", "Strategy", "Survival",
]
BINARY_FEATURES = ["is_indie", "has_multiplayer", "early_access", "controller_support"]
NUMERIC_FEATURES = [
    "release_year", "team_size", "price_usd", "languages_supported",
    "file_size_gb", "metacritic_score", "wishlists_k", "trailer_views_k",
]
INPUT_FEATURES = ["genre"] + BINARY_FEATURES + NUMERIC_FEATURES

# Columns that are never model inputs (see A1 section 1 on leakage)
OUTCOMES = ["num_reviews", "owners_k", "peak_concurrent_players", "revenue_musd", "hit"]
POST_LAUNCH = ["steam_positive_pct", "dlc_count"]

# Skewed columns that get a log1p transform (A1 section 4)
LOG_FEATURES = ["wishlists_k", "trailer_views_k", "file_size_gb", "team_size", "views_per_wishlist"]


def prepare(data: pd.DataFrame) -> pd.DataFrame:
    """Engineered features + log transforms, exactly as in A1.

    Works row by row and learns nothing from the data, so it is safe to run
    on a single API request.
    """
    X = data.copy()
    X["is_free"] = (X["price_usd"] == 0).astype(int)
    X["views_per_wishlist"] = X["trailer_views_k"] / X["wishlists_k"].clip(lower=0.1)
    X["years_on_market"] = 2025 - X["release_year"]
    X = X.drop(columns="release_year")
    for col in LOG_FEATURES:
        X["log_" + col] = np.log1p(X.pop(col))  # e.g. wishlists_k -> log_wishlists_k
    return X
