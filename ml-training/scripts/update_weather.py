"""
Extends ml-training/data/raw/weather_<city>.csv forward (and fills the gap)
from its last date to a chosen end date, using the SAME Open-Meteo variables
and the SAME hourly->daily aggregation as fetch_weather.py, so new rows are
consistent with what the model was trained on.

Open-Meteo's ERA5 archive lags real time by ~5 days, so for the most recent
days this falls back to the forecast API's `past_days` (model analysis data).
Those last few days are slightly different in provenance from ERA5 - small,
but worth knowing when you read next-day backtest errors for the final days.

Run from ml-training/scripts/ (needs internet; untested in the authoring sandbox):
    python update_weather.py                       # up to yesterday
    python update_weather.py --end 2025-06-03      # up to a specific date
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent))
from fetch_weather import ARCHIVE_URL, CITY_COORDINATES, HOURLY_VARS, RAW_DIR  # noqa: E402

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_LAG_DAYS = 6  # be conservative: ERA5 is ~5 days behind


def _to_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    daily = hourly.resample("D").agg({
        "temperature_2m": "mean", "relative_humidity_2m": "mean", "wind_speed_10m": "max",
        "shortwave_radiation": "sum", "precipitation": "sum",
    })
    daily.columns = ["temperature_c", "humidity_pct", "wind_speed_kmph", "solar_irradiance", "precipitation_mm"]
    daily.index.name = "date"
    return daily


def _hourly(url: str, params: dict) -> pd.DataFrame:
    r = requests.get(url, params={**params, "hourly": HOURLY_VARS, "timezone": "Asia/Kolkata"}, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def fetch_range(lat: float, lon: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    parts = []
    archive_end = min(end, pd.Timestamp.today().normalize() - pd.Timedelta(days=ARCHIVE_LAG_DAYS))
    if start <= archive_end:
        parts.append(_hourly(ARCHIVE_URL, {"latitude": lat, "longitude": lon,
                                            "start_date": start.date().isoformat(),
                                            "end_date": archive_end.date().isoformat()}))
    tail_start = max(start, archive_end + pd.Timedelta(days=1))
    if tail_start <= end:
        past_days = (pd.Timestamp.today().normalize() - tail_start).days + 1
        h = _hourly(FORECAST_URL, {"latitude": lat, "longitude": lon, "past_days": min(past_days, 92), "forecast_days": 1})
        parts.append(h.loc[tail_start:end + pd.Timedelta(hours=23)])
    return _to_daily(pd.concat(parts).sort_index())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default=None, help="Last date to fetch (default: yesterday)")
    args = ap.parse_args()
    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.today().normalize() - pd.Timedelta(days=1)

    for city, (lat, lon) in CITY_COORDINATES.items():
        path = RAW_DIR / f"weather_{city.lower()}.csv"
        old = pd.read_csv(path, index_col="date", parse_dates=True)
        start = old.index.max() + pd.Timedelta(days=1)
        if start > end:
            print(f"{city}: already up to {old.index.max().date()}"); continue
        new = fetch_range(lat, lon, start, end)
        new = new.loc[~new.index.isin(old.index)]
        pd.concat([old, new]).sort_index().to_csv(path)
        print(f"{city}: +{len(new)} days ({new.index.min().date()}..{new.index.max().date()})")
        time.sleep(1)


if __name__ == "__main__":
    main()