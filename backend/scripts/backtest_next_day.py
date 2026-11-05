"""
Real-world next-day test of the already-trained LSTM on the extended data.

For every date D in [--start, --end] with a valid 14-day window, the model
predicts demand for D+1; that is compared to the actual D+1 and to the naive
persistence baseline (tomorrow = today). Persistence is the bar that matters:
a forecaster that can't beat it is adding no value (the same check that caught
the early Phase-3 model).

Gap-safe: the frame is re-indexed to a strict daily calendar BEFORE lag
features are computed, so lags/rolling stats never straddle the missing months
between 2024-09-29 and the first NLDC file. Windows touching the gap are
skipped, not faked.

Run from repo root (needs TensorFlow + promoted models, like verify_ml_pipeline.py):
    python -m backend.scripts.backtest_next_day --data-dir ml-training/data --start 2025-07-01
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backend.app.ml import feature_engineering as fe
from backend.app.ml.interfaces import ForecastHorizon, ForecastRequest
from backend.app.ml.lstm_model import LSTMForecaster
from backend.app.ml.preprocessing import InsufficientHistoryError

CITIES = ["Delhi", "Mumbai", "Pune", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad"]


def gap_safe_provider(data_dir: Path):
    cache: dict[str, pd.DataFrame] = {}

    def provider(city: str) -> pd.DataFrame:
        if city not in cache:
            df = fe.load_city_dataset(city, data_dir)
            df = df.asfreq("D")            # explicit NaN rows for missing days
            cache[city] = fe.add_lag_features(df)
        return cache[city]
    return provider


def metrics(y, p):
    e = p - y
    return dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)), MAPE=100 * np.mean(np.abs(e / y)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--start", default="2025-01-01", help="first as_of_date to test")
    ap.add_argument("--end", default=None, help="last as_of_date (default: last day with a next-day actual)")
    ap.add_argument("--cities", nargs="*", default=CITIES)
    args = ap.parse_args()

    provider = gap_safe_provider(args.data_dir)
    forecaster = LSTMForecaster(feature_data_provider=provider, lookback=fe.LOOKBACK_DAYS)
    rows = []

    for city in args.cities:
        df = provider(city)
        last_actual = df["total_demand_mw"].dropna().index.max()
        end = min(pd.Timestamp(args.end) if args.end else last_actual - pd.Timedelta(days=1), last_actual - pd.Timedelta(days=1))
        skipped = 0
        for d in pd.date_range(args.start, end, freq="D"):
            tgt = d + pd.Timedelta(days=1)
            if pd.isna(df.get("total_demand_mw", pd.Series()).get(d)) or pd.isna(df["total_demand_mw"].get(tgt)):
                skipped += 1; continue
            try:
                r = forecaster.predict(ForecastRequest(city=city, horizon=ForecastHorizon.NEXT_DAY, as_of_date=d.date()))
            except InsufficientHistoryError:
                skipped += 1; continue
            rows.append(dict(city=city, as_of=d.date(), target=tgt.date(), model_version=r.model_version,
                             actual_mw=df.at[tgt, "total_demand_mw"], pred_mw=r.predicted_mw,
                             persistence_mw=df.at[d, "total_demand_mw"]))
        print(f"{city}: tested {sum(1 for x in rows if x['city']==city)} days, skipped {skipped} (gap/NaN windows)")

    if not rows:
        raise SystemExit("No testable dates. Check that >=21 contiguous days exist after the gap (14 window + 7 for lag_7).")

    res = pd.DataFrame(rows)
    res.to_csv("backtest_next_day_results.csv", index=False)

    summ = []
    for city, g in res.groupby("city"):
        m, b = metrics(g.actual_mw, g.pred_mw), metrics(g.actual_mw, g.persistence_mw)
        summ.append(dict(city=city, n=len(g), LSTM_MAE=m["MAE"], LSTM_MAPE=m["MAPE"],
                         persist_MAE=b["MAE"], persist_MAPE=b["MAPE"],
                         beats_persistence=m["MAE"] < b["MAE"]))
    print("\n" + pd.DataFrame(summ).round(2).to_string(index=False))
    print("\nPer-day results -> backtest_next_day_results.csv")


if __name__ == "__main__":
    main()