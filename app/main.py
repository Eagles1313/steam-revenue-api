"""FastAPI app: Steam game lifetime revenue forecast (Assignment 2).

Run locally from the project root:
    uvicorn app.main:app --reload
then open http://127.0.0.1:8000/docs
"""

import logging
import os
import secrets
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.model_service import ModelNotLoadedError, ModelService
from app.schemas import BatchRequest, BatchResponse, ErrorResponse, GameFeatures, PredictionResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("steam_api")

service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()  # load once at startup, not on every request
    yield


app = FastAPI(
    title="Steam Game Revenue Forecast API",
    description=(
        "Predicts a Steam game's lifetime revenue from 13 launch-week features, using the tuned Ridge "
        "model from Assignment 1 (test RMSE 0.678 on log revenue, R² 0.835).\n\n"
        "If the server has an `API_KEY` set (the cloud version does), click **Authorize** and enter it "
        "before calling `/predict`."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ---------- API key (only enforced when the API_KEY environment variable is set) ----------
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(key: str | None = Security(api_key_header)) -> None:
    expected = os.getenv("API_KEY")
    if not expected:
        return  # local mode: no key needed
    if key is None or not secrets.compare_digest(key, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid API key. Send it in the X-API-Key header.")


# ---------- error handling: every error comes back in the same {error, message, details} shape ----------
@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    details = []
    for err in exc.errors():
        if err["type"] == "json_invalid":  # body isn't valid JSON at all
            details.append({"field": "body", "problem": f"request body isn't valid JSON ({err.get('ctx', {}).get('error', 'parse error')})", "input": None})
            continue
        loc = [str(p) for p in err["loc"] if p != "body"]
        details.append({
            "field": ".".join(loc) or "body",
            "problem": err["msg"].replace("Value error, ", ""),
            "input": err.get("input") if not isinstance(err.get("input"), (dict, list)) else None,
        })
    return JSONResponse(status_code=422, content={
        "error": "invalid_input",
        "message": f"{len(details)} problem(s) with the request. Fix the fields listed in details.",
        "details": details,
    })


@app.exception_handler(StarletteHTTPException)  # also catches 404/405 from routing
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    codes = {401: "unauthorized", 404: "not_found", 405: "method_not_allowed", 503: "model_unavailable"}
    return JSONResponse(status_code=exc.status_code,
                        content={"error": codes.get(exc.status_code, "http_error"), "message": exc.detail})


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("Unexpected error on %s", request.url.path)
    return JSONResponse(status_code=500, content={
        "error": "internal_error",
        "message": "Something went wrong on the server while making the prediction. Please try again.",
    })


@app.middleware("http")
async def add_timing(request: Request, call_next):
    """Log each request and return the processing time in a header (for the performance checks)."""
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.1f}"
    logger.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


def _predict_or_raise(games: list[GameFeatures]):
    try:
        return service.predict(games)
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=f"The model isn't available right now ({exc}).")


# ---------- endpoints ----------
@app.get("/", tags=["info"])
def root():
    return {
        "message": "Steam game revenue forecast API. See /docs to try it.",
        "endpoints": {"health": "/health", "model_info": "/model-info",
                      "predict": "POST /predict", "batch": "POST /predict/batch", "docs": "/docs"},
    }


@app.get("/health", tags=["info"])
def health():
    """Used by the cloud host to check the service is up."""
    return {"status": "ok" if service.is_loaded else "degraded",
            "model_loaded": service.is_loaded,
            "model_version": service.metadata.get("model_version")}


@app.get("/model-info", tags=["info"])
def model_info():
    """What the model expects and how well it did on the A1 test set."""
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="The model isn't loaded.")
    keys = ["model_version", "model_type", "best_alpha", "cv_rmse_log", "test_rmse_log", "test_r2_log",
            "test_within_2x_pct", "n_train", "n_test", "input_features", "genres", "training_ranges", "trained_at"]
    return {k: service.metadata.get(k) for k in keys}


@app.post("/predict", response_model=PredictionResponse, tags=["predict"],
          responses={401: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
          dependencies=[Depends(verify_api_key)])
def predict(game: GameFeatures):
    """Forecast lifetime revenue for one game."""
    result = _predict_or_raise([game])[0]
    return PredictionResponse(model_version=service.metadata["model_version"], **result.model_dump())


@app.post("/predict/batch", response_model=BatchResponse, tags=["predict"],
          responses={401: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
          dependencies=[Depends(verify_api_key)])
def predict_batch(request: BatchRequest):
    """Forecast revenue for up to 100 games at once (same order as sent)."""
    results = _predict_or_raise(request.games)
    return BatchResponse(model_version=service.metadata["model_version"], count=len(results), predictions=results)
