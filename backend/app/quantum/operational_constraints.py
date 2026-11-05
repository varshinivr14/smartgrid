"""Conservative operating limits for single-period dispatch optimization.

Installed capacity is not the same as capacity available at a particular
operating point. This module applies transparent, configurable deratings using
the latest weather record already ingested by the project. It deliberately
does not claim to replace plant telemetry or an ISO interconnection study.
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd

from app.ml.v2_policy import ML_TRAINING_DIR
from app.quantum.generation_capacity import GenerationCapacity


def _bounded_float(name: str, default: float, lower: float, upper: float) -> float:
    try:
        value = float(os.getenv(name, default))
    except ValueError:
        return default
    return min(upper, max(lower, value))


def _latest_weather(city: str, as_of_date: date | None) -> pd.Series | None:
    path = Path(ML_TRAINING_DIR) / "data" / "raw" / f"weather_{city.lower()}.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path, index_col="date", parse_dates=True).sort_index()
    if frame.empty:
        return None
    if as_of_date is not None:
        frame = frame.loc[:pd.Timestamp(as_of_date)]
    return None if frame.empty else frame.iloc[-1]


def _solar_availability(irradiance: float) -> float:
    return min(1.0, max(0.0, irradiance / 1000.0))


def _wind_availability(speed_kmph: float) -> float:
    # Simplified turbine power curve: cut-in 3 km/h, rated at 43.2 km/h,
    # cut-out at 90 km/h. The curve is intentionally conservative.
    if speed_kmph <= 3.0 or speed_kmph >= 90.0:
        return 0.0
    if speed_kmph >= 43.2:
        return 1.0
    return ((speed_kmph**3) - (3.0**3)) / ((43.2**3) - (3.0**3))


def operational_capacity(
    city: str,
    capacity: GenerationCapacity,
    as_of_date: date | None = None,
) -> tuple[GenerationCapacity, dict[str, float | str]]:
    """Return weather/availability-adjusted capacity and its audit metadata."""
    weather = _latest_weather(city, as_of_date)
    coal_factor = _bounded_float("GRID_COAL_AVAILABILITY", 0.85, 0.0, 1.0)
    hydro_factor = _bounded_float("GRID_HYDRO_AVAILABILITY", 0.90, 0.0, 1.0)

    if weather is None:
        solar_factor = _bounded_float("GRID_SOLAR_AVAILABILITY", 0.85, 0.0, 1.0)
        wind_factor = _bounded_float("GRID_WIND_AVAILABILITY", 0.35, 0.0, 1.0)
        weather_source = "configured fallback; no weather record available"
    else:
        solar_factor = _solar_availability(float(weather["solar_irradiance"]))
        wind_factor = _wind_availability(float(weather["wind_speed_kmph"]))
        weather_source = "latest ingested weather record"

    adjusted = GenerationCapacity(
        coal_mw=capacity.coal_mw * coal_factor,
        hydro_mw=capacity.hydro_mw * hydro_factor,
        wind_mw=capacity.wind_mw * wind_factor,
        solar_mw=capacity.solar_mw * solar_factor,
    )
    return adjusted, {
        "coal_availability": round(coal_factor, 4),
        "hydro_availability": round(hydro_factor, 4),
        "wind_availability": round(wind_factor, 4),
        "solar_availability": round(solar_factor, 4),
        "weather_source": weather_source,
    }


def import_limit_mw(target_demand_mw: float) -> float:
    """Conservative interconnection limit, configurable for a real city limit."""
    fraction = _bounded_float("GRID_IMPORT_CAPACITY_FRACTION", 0.70, 0.0, 1.0)
    return target_demand_mw * fraction


def battery_available_mw(power_rating_mw: float) -> float:
    """Available discharge power from configured current SOC (default 50%)."""
    soc = _bounded_float("GRID_BATTERY_SOC_PCT", 50.0, 0.0, 100.0)
    return power_rating_mw * soc / 100.0


def battery_charge_available_mw(power_rating_mw: float) -> float:
    """Charging headroom; defaults to zero without explicit telemetry."""
    headroom = _bounded_float("GRID_BATTERY_CHARGE_HEADROOM_PCT", 0.0, 0.0, 100.0)
    return power_rating_mw * headroom / 100.0
