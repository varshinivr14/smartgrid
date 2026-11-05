"""
Diagnostic: is a city's currently-promoted LSTM target scaler fit on
DELTAS (change from yesterday) or ABSOLUTE demand levels?

This reuses the exact diagnostic quantum_optimization/scripts/
forecast_to_dispatch.py's docstring already validated for this project:
"a 'next-day' forecast that was 106% above today's real value, traced to
day_scaler.mean_ being ~167 (a plausible average RAW DEMAND LEVEL, not a
plausible average day-to-day CHANGE)." That script detected this via
scaler FILENAME (two different candidate names existed for pre/post-fix
models). backend/app/ml/model_registry.py only ever uses one fixed
filename regardless of era, so filename-based detection isn't available
here -- this script checks the scaler's fitted statistics directly
instead, which is the more robust signal anyway.

A StandardScaler's .mean_ is the average of whatever it was fit on. If it
was fit on day-to-day CHANGES (deltas), the mean should be small --
demand doesn't typically jump by thousands of MW from one day to the
next. If it was fit on ABSOLUTE demand levels, the mean will be roughly
the city's average total demand -- hundreds to thousands of MW.

Run from backend/:
    python check_scaler_type.py Ahmedabad
    python check_scaler_type.py Chennai
"""
import sys

import joblib

from app.ml import model_registry


def check_city(city: str) -> None:
    version = model_registry.current_version(city)
    paths = model_registry.paths_for(city, version)

    day_scaler = joblib.load(paths.next_day_scaler_path)
    week_scaler = joblib.load(paths.next_week_scaler_path)

    print(f"\n{city} (version {version}):")
    print(f"  next_day_scaler.mean_  = {day_scaler.mean_}")
    print(f"  next_day_scaler.scale_ = {day_scaler.scale_}")
    print(f"  next_week_scaler.mean_  = {week_scaler.mean_}")
    print(f"  next_week_scaler.scale_ = {week_scaler.scale_}")

    day_mean = abs(float(day_scaler.mean_[0]))
    if day_mean < 500:
        print(f"  -> VERDICT: mean magnitude ({day_mean:.1f}) is small -- looks like a DELTA scaler "
              f"(post delta-target-fix). evaluator.py's anchor-addition reconstruction is CORRECT for this model.")
    else:
        print(f"  -> VERDICT: mean magnitude ({day_mean:.1f}) is large, comparable to real city demand -- "
              f"looks like an ABSOLUTE-LEVEL scaler (pre delta-target-fix, matching the exact failure mode "
              f"forecast_to_dispatch.py's docstring already documented). Adding the anchor to this model's "
              f"predictions DOUBLE-COUNTS it -- this is almost certainly the Ahmedabad chart bug.")


if __name__ == "__main__":
    cities = sys.argv[1:] or ["Ahmedabad", "Chennai", "Hyderabad", "Kolkata", "Mumbai"]
    for city in cities:
        try:
            check_city(city)
        except Exception as e:  # noqa: BLE001 -- diagnostic script, show every city's result even if one fails
            print(f"\n{city}: [ERROR] {e}")