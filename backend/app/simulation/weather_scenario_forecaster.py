"""
What-if weather forecasts on the v2 models. A WeatherPerturbation edits ONLY the observed weather
columns inside the 14-day lookback window ending at as_of_date; demand history and calendar are
untouched. The SAME trained models then forecast from the edited inputs (V2Forecaster.forecast_with_weather),
so a scenario forecast is the model reacting to different weather, not a separate calculation. Nothing
is cached or persisted, so a scenario can never leak into normal forecasts.
"""
from __future__ import annotations

from datetime import date

import pandas as pd

from app.ml.interfaces import ForecastHorizon, ForecastResult
from app.simulation.scenarios import WeatherPerturbation

LOOKBACK_DAYS = 14


def apply_perturbation(df: pd.DataFrame, perturbation: WeatherPerturbation, as_of_date: date,
                       lookback: int = LOOKBACK_DAYS) -> pd.DataFrame:
    """Returns a COPY with weather columns altered across the lookback window ending at as_of_date."""
    perturbed = df.copy(deep=True)
    as_of_ts = pd.Timestamp(as_of_date)
    mask = (perturbed.index >= as_of_ts - pd.Timedelta(days=lookback - 1)) & (perturbed.index <= as_of_ts)

    perturbed.loc[mask, "temperature_c"] += perturbation.temperature_c_delta
    perturbed.loc[mask, "humidity_pct"] = (perturbed.loc[mask, "humidity_pct"] + perturbation.humidity_pct_delta).clip(0, 100)
    perturbed.loc[mask, "wind_speed_kmph"] = (perturbed.loc[mask, "wind_speed_kmph"] + perturbation.wind_speed_kmph_delta).clip(lower=0)
    perturbed.loc[mask, "solar_irradiance"] = (perturbed.loc[mask, "solar_irradiance"] * perturbation.solar_irradiance_multiplier).clip(lower=0)
    perturbed.loc[mask, "precipitation_mm"] = (perturbed.loc[mask, "precipitation_mm"] + perturbation.precipitation_mm_delta).clip(lower=0)
    return perturbed


def forecast_under_scenario(forecaster, city: str, perturbation: WeatherPerturbation, as_of_date: date,
                            horizon: ForecastHorizon = ForecastHorizon.NEXT_DAY) -> ForecastResult:
    return forecaster.forecast_with_weather(
        city, as_of_date, horizon, lambda df: apply_perturbation(df, perturbation, as_of_date))