"""Loads the saved model once and turns validated inputs into predictions."""

import json
import logging
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.features import BINARY_FEATURES, INPUT_FEATURES
from app.schemas import GameFeatures, Prediction, RevenueRange

logger = logging.getLogger("steam_api")

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "steam_revenue_ridge_model.pkl"
METADATA_PATH = ROOT / "models" / "model_metadata.json"


class ModelNotLoadedError(RuntimeError):
    """Raised when a prediction is requested but no model is available."""


class ModelService:
    def __init__(self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH):
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.model = None
        self.metadata: dict = {}
        self.load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        """Load the pickle + metadata. If the pickle can't be read (missing, or saved
        with a different scikit-learn version), retrain it from the CSV instead of crashing."""
        try:
            self.model = joblib.load(self.model_path)
            self.metadata = json.loads(self.metadata_path.read_text())
            self.load_error = None
            logger.info("Loaded model v%s from %s", self.metadata.get("model_version"), self.model_path.name)
        except Exception as exc:  # noqa: BLE001 - any load failure triggers the fallback
            logger.warning("Could not load saved model (%s). Retraining from data/ instead.", exc)
            try:
                from train import build_and_save  # imported here so the API doesn't need it normally

                build_and_save(verbose=False)
                self.model = joblib.load(self.model_path)
                self.metadata = json.loads(self.metadata_path.read_text())
                self.load_error = None
                logger.info("Retrained and loaded model v%s", self.metadata.get("model_version"))
            except Exception as exc2:  # noqa: BLE001
                self.model = None
                self.load_error = f"{type(exc2).__name__}: {exc2}"
                logger.error("Model unavailable: %s", self.load_error)

    def _range_warnings(self, game: GameFeatures) -> list[str]:
        """Flag inputs that are valid but outside what the model was trained on."""
        warnings = []
        for col, (lo, hi) in self.metadata.get("training_ranges", {}).items():
            value = getattr(game, col)
            if value < lo or value > hi:
                side = "below" if value < lo else "above"
                warnings.append(
                    f"{col}={value:g} is {side} the training range ({lo:g} to {hi:g}); "
                    "the prediction is an extrapolation, treat it with caution"
                )
        return warnings

    def predict(self, games: list[GameFeatures]) -> list[Prediction]:
        if not self.is_loaded:
            raise ModelNotLoadedError(self.load_error or "model not loaded")

        rows = [g.model_dump() for g in games]
        X = pd.DataFrame(rows, columns=INPUT_FEATURES)
        X[BINARY_FEATURES] = X[BINARY_FEATURES].astype(int)  # model was trained on 0/1

        log_preds = np.asarray(self.model.predict(X), dtype=float)
        rmse = float(self.metadata.get("test_rmse_log", 0.678))

        results = []
        for game, log_pred in zip(games, log_preds):
            if not math.isfinite(log_pred):
                raise ValueError("model returned a non-finite prediction")
            revenue = math.exp(log_pred)
            results.append(Prediction(
                predicted_revenue_usd_millions=round(revenue, 4),
                predicted_revenue_usd=round(revenue * 1_000_000, 2),
                typical_range=RevenueRange(
                    low_usd_millions=round(revenue / math.exp(rmse), 4),
                    high_usd_millions=round(revenue * math.exp(rmse), 4),
                ),
                log_revenue=round(float(log_pred), 4),
                warnings=self._range_warnings(game),
            ))
        return results
