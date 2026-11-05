"""
Dashboard-facing forecast endpoints backed by the v2 pipeline. Include this router BEFORE the old
forecast router in main.py: for the paths below FastAPI uses the first matching route, so the old
/latest-available-date, /loss-curve and /actual-vs-predicted handlers are superseded without
editing forecast.py (delete them whenever you like).

  GET /forecast/live                          latest logged forecast per city & horizon (chosen model)
  GET /forecast/live/scorecard                prospective accuracy: forecasts scored once the day happened
  GET /forecast/{city}/latest-available-date  newest day with a full 14-day window
  GET /forecast/{city}/accuracy               held-out test accuracy: chosen model vs persistence etc.
  GET /forecast/{city}/actual-vs-predicted    test-period actual vs predicted (?horizon=next_day|next_week)
  GET /forecast/{city}/loss-curve             retired: always [] (GBT has no loss curve; kept so old UI doesn't break)
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps_forecast import get_forecaster
from app.core.rbac import require_any_authenticated_role
from app.ml.interfaces import ForecastHorizon, ForecastRequest
from app.ml.model_registry import ModelNotFoundError
from app.ml import v2_analytics as analytics
from app.ml.preprocessing import InsufficientHistoryError

router = APIRouter(prefix="/forecast", tags=["forecast-v2"])

SUPPORTED_CITIES = {"Delhi", "Mumbai", "Pune", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad"}


def _check_city(city: str) -> str:
    match = next((c for c in SUPPORTED_CITIES if c.lower() == city.lower()), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"'{city}' is not a supported city.")
    return match


@router.get("/live")
def live_forecasts(_user=Depends(require_any_authenticated_role)) -> list[dict]:
    """Return forecasts generated from the newest complete data window."""
    forecaster = get_forecaster()
    rows = []
    for city in sorted(SUPPORTED_CITIES):
        try:
            as_of = forecaster.latest_available_date(city)
            for horizon in ("next_day", "next_week"):
                result = forecaster.predict(
                    ForecastRequest(city, ForecastHorizon(horizon), as_of)
                )
                _, today_mw = forecaster.latest_observation(city)
                rows.append({
                    "city": city,
                    "horizon": horizon,
                    "as_of": result.as_of_date.isoformat(),
                    "target_date": result.target_date.isoformat(),
                    "today_mw": today_mw,
                    "forecast_mw": result.predicted_mw,
                    "model_version": result.model_version,
                })
        except (FileNotFoundError, InsufficientHistoryError, ModelNotFoundError, ValueError):
            continue
    return rows


@router.get("/live/scorecard")
def live_scorecard(_user=Depends(require_any_authenticated_role)) -> dict:
    return analytics.live_scorecard()


@router.get("/{city}/latest-available-date")
def latest_available_date(city: str, _user=Depends(require_any_authenticated_role)) -> dict:
    city = _check_city(city)
    try:
        d = get_forecaster().latest_available_date(city)
    except InsufficientHistoryError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return {"city": city, "latest_available_date": str(d)}


@router.get("/{city}/accuracy")
def accuracy(city: str, _user=Depends(require_any_authenticated_role)) -> dict:
    try:
        return analytics.accuracy(_check_city(city))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.get("/{city}/actual-vs-predicted")
def actual_vs_predicted(city: str, horizon: Literal["next_day", "next_week"] = "next_day",
                        _user=Depends(require_any_authenticated_role)) -> list[dict]:
    try:
        return analytics.actual_vs_predicted(_check_city(city), horizon)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.get("/{city}/loss-curve")
def loss_curve(city: str, _user=Depends(require_any_authenticated_role)) -> list:
    _check_city(city)
    return []