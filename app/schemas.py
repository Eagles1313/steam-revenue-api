"""Request and response schemas.

Pydantic checks every request before it reaches the model: types, ranges,
missing fields, unknown fields and genre names. Anything invalid is rejected
with a 422 error that says which field is wrong and why.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.features import GENRES, OUTCOMES, POST_LAUNCH

_GENRE_LOOKUP = {g.lower(): g for g in GENRES}

EXAMPLE_GAME = {
    "genre": "Survival",
    "is_indie": True,
    "has_multiplayer": True,
    "early_access": True,
    "controller_support": False,
    "release_year": 2024,
    "team_size": 8,
    "price_usd": 19.99,
    "languages_supported": 6,
    "file_size_gb": 6.5,
    "metacritic_score": 78,
    "wishlists_k": 35.0,
    "trailer_views_k": 120.0,
}


class GameFeatures(BaseModel):
    """The 13 launch-week inputs for one game."""

    # reject fields the model doesn't use, so typos don't get silently ignored
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE_GAME})

    genre: str = Field(..., description=f"One of: {', '.join(GENRES)} (not case-sensitive)")
    is_indie: bool = Field(..., description="Indie developer? true/false (or 1/0)")
    has_multiplayer: bool = Field(..., description="Has multiplayer? true/false")
    early_access: bool = Field(..., description="Launched in Early Access? true/false")
    controller_support: bool = Field(..., description="Supports controllers? true/false")
    release_year: int = Field(..., ge=2003, le=2030, description="Release year (Steam launched in 2003)")
    team_size: int = Field(..., ge=1, le=5000, description="Number of developers")
    price_usd: float = Field(..., ge=0, le=200, allow_inf_nan=False, description="Launch price in USD (0 = free-to-play)")
    languages_supported: int = Field(..., ge=1, le=50, description="Number of supported languages")
    file_size_gb: float = Field(..., gt=0, le=1000, allow_inf_nan=False, description="Install size in GB")
    metacritic_score: int = Field(..., ge=0, le=100, description="Critic score at launch (0 to 100)")
    wishlists_k: float = Field(..., ge=0, le=100_000, allow_inf_nan=False, description="Wishlists before launch, in thousands")
    trailer_views_k: float = Field(..., ge=0, le=10_000_000, allow_inf_nan=False, description="Trailer views, in thousands")

    @model_validator(mode="before")
    @classmethod
    def block_leaky_fields(cls, data: Any) -> Any:
        """Give a clear message if someone sends a post-launch or outcome column."""
        if isinstance(data, dict):
            leaky = [k for k in data if k in POST_LAUNCH + OUTCOMES]
            if leaky:
                raise ValueError(
                    f"{', '.join(leaky)} can't be used as input: these are only known after launch "
                    "(the model is a launch-week forecast, see the README)"
                )
        return data

    @field_validator("genre", mode="before")
    @classmethod
    def normalize_genre(cls, value: Any) -> str:
        """Accept any capitalization ('rpg', ' Rpg ') but only the 12 known genres."""
        if not isinstance(value, str):
            raise ValueError("genre must be text")
        match = _GENRE_LOOKUP.get(value.strip().lower())
        if match is None:
            raise ValueError(f"unknown genre '{value}'. Allowed: {', '.join(GENRES)}")
        return match


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    games: list[GameFeatures] = Field(..., min_length=1, max_length=100, description="1 to 100 games")


class RevenueRange(BaseModel):
    low_usd_millions: float
    high_usd_millions: float


class Prediction(BaseModel):
    predicted_revenue_usd_millions: float = Field(..., description="Point forecast of lifetime revenue")
    predicted_revenue_usd: float
    typical_range: RevenueRange = Field(..., description="Prediction x/÷ exp(test RMSE): roughly 2 in 3 games land in this range")
    log_revenue: float = Field(..., description="Raw model output, log(revenue in USD millions)")
    warnings: list[str] = Field(default_factory=list, description="Inputs outside the training data range")


class PredictionResponse(Prediction):
    model_version: str


class BatchResponse(BaseModel):
    model_version: str
    count: int
    predictions: list[Prediction]


class ErrorResponse(BaseModel):
    error: str
    message: str
    details: list[dict] | None = None
