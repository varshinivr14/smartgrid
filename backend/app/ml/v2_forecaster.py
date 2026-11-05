"""
Forecaster backed by the v2 models (GBT + LSTM) trained in ml-training/v2/.
Implements the same `Forecaster` interface as the old LSTMForecaster, so the
use cases / routers don't change.

Single source of truth: features are built by ml-training/v2/common.py - the
SAME code used in training - imported here rather than copied, so training and
serving cannot drift apart.

Caching: the feature dataset is rebuilt only when a city's demand/weather CSV
changes on disk (e.g. after daily_refresh.py), and models are reloaded only
when their meta.json changes (e.g. after a retrain) - no restart needed.

Which model answers is chosen PER HORIZON: `choice_by_horizon` maps "next_day"/
"next_week" to "gbt", "lstm" or "avg" (mean of the two). Default follows the
first real comparison: next_day -> gbt, next_week -> avg. Override for one city
with `per_city_choice={("Delhi", "next_week"): "gbt"}`.
"""
from __future__ import annotations

import json
import sys
import threading
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .interfaces import Forecaster, ForecastHorizon, ForecastRequest, ForecastResult
from .model_registry import ModelNotFoundError
from .preprocessing import InsufficientHistoryError
from .v2_policy import ML_TRAINING_DIR, policy_choice


class V2Forecaster(Forecaster):
    def __init__(self, ml_training_dir: Path | None = None, mode: str = "final",
                 per_city_choice: dict[tuple, str] | None = None):
        v2_dir = Path(ml_training_dir or ML_TRAINING_DIR) / "v2"
        if not v2_dir.exists():
            raise FileNotFoundError(f"v2 pipeline not found at {v2_dir}")
        if str(v2_dir) not in sys.path:
            sys.path.insert(0, str(v2_dir))
        import common  # ml-training/v2/common.py
        self._c = common
        self._mode = mode
        self._per_city = per_city_choice or {}
        self._ds: dict[str, tuple] = {}
        self._models: dict[tuple, tuple] = {}
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- data
    def _dataset(self, city: str):
        c = self._c
        paths = [c.DATA_DIR / "processed" / f"{city.lower()}.csv", c.DATA_DIR / "raw" / f"weather_{city.lower()}.csv"]
        try:
            stamp = tuple(p.stat().st_mtime for p in paths)
        except FileNotFoundError as e:
            raise InsufficientHistoryError(f"No data files for '{city}': {e}") from e
        hit = self._ds.get(city)
        if hit and hit[0] == stamp:
            return hit[1]
        ds = c.build_dataset(city, c.DATA_DIR, for_inference=True)
        self._ds[city] = (stamp, ds)
        return ds

    def latest_available_date(self, city: str) -> date:
        with self._lock:
            ds = self._dataset(city)
            if len(ds.dates) == 0:
                raise InsufficientHistoryError(f"{city}: no date has a complete lookback window.")
            return ds.dates[-1].date()

    def latest_observation(self, city: str) -> tuple[date, float]:
        """Return the newest observed demand used as the forecast anchor."""
        with self._lock:
            ds = self._dataset(city)
            if len(ds.dates) == 0:
                raise InsufficientHistoryError(f"{city}: no date has a complete lookback window.")
            i = len(ds.dates) - 1
            return ds.dates[i].date(), round(float(ds.anchor[i]), 3)

    # ---------------------------------------------------------------- models
    def _meta_path(self, city: str, kind: str) -> Path:
        return self._c.MODELS_DIR / city.lower() / f"{kind}_{self._mode}" / "meta.json"

    def _load(self, city: str, kind: str):
        mp = self._meta_path(city, kind)
        if not mp.exists():
            return None
        stamp = mp.stat().st_mtime
        hit = self._models.get((city, kind))
        if hit and hit[0] == stamp:
            return hit[1]
        d, meta = mp.parent, json.loads(mp.read_text())
        if kind == "gbt":
            import joblib
            obj = {"meta": meta, 1: joblib.load(d / "next_day.joblib"), 7: joblib.load(d / "next_week.joblib")}
        else:
            from tensorflow import keras
            obj = {"meta": meta, "nets": [keras.models.load_model(d / f"seed{s}.keras") for s in range(meta["seeds"])]}
        self._models[(city, kind)] = (stamp, obj)
        return obj

    def _predict_one(self, kind: str, obj, ds, i: int, h: int) -> float:
        if kind == "gbt":
            X = ds.X_tab.iloc[[i]].to_numpy(dtype=np.float32)
            return float(ds.anchor[i] * (1 + obj[h].predict(X)[0]))
        m = obj["meta"]
        xs = ((ds.X_seq[[i]] - np.array(m["x_mean"])) / np.array(m["x_std"])).astype(np.float32)
        xc = ds.X_cal[[i]].astype(np.float32)
        name = "next_day" if h == 1 else "next_week"
        z = np.mean([n.predict({"seq": xs, "target_cal": xc}, verbose=0)[name].ravel()[0] for n in obj["nets"]])
        j = 0 if h == 1 else 1
        return float(ds.anchor[i] * (1 + z * m["y_std"][j] + m["y_mean"][j]))

    def _kinds(self, city: str, horizon: str = "next_day") -> tuple:
        choice = self._per_city.get((city, horizon), policy_choice(city, horizon))
        return ("gbt", "lstm") if choice == "avg" else (choice,)

    # ---------------------------------------------------------------- Forecaster API
    def model_version(self, city: str, horizon: str | None = None) -> str:
        stamps, kinds = [], []
        hs = [horizon] if horizon else ["next_day", "next_week"]
        for k in sorted({k for h in hs for k in self._kinds(city, h)}):
            mp = self._meta_path(city, k)
            if mp.exists():
                kinds.append(k)
                stamps.append(json.loads(mp.read_text())["trained_at"])
        if not kinds:
            raise ModelNotFoundError(f"No v2 '{self._mode}' models for '{city}'. Train them first.")
        return f"v2-{'+'.join(kinds)}-{max(stamps).replace('-', '').replace(':', '')}"[:50]

    def _predict_on(self, ds, request: ForecastRequest) -> ForecastResult:
        if request.horizon not in (ForecastHorizon.NEXT_DAY, ForecastHorizon.NEXT_WEEK):
            raise ValueError(f"Unsupported horizon: {request.horizon}")
        h = 1 if request.horizon == ForecastHorizon.NEXT_DAY else 7
        as_of = pd.Timestamp(request.as_of_date)
        if as_of not in ds.dates:
            latest = ds.dates[-1].date() if len(ds.dates) else "none"
            raise InsufficientHistoryError(
                f"No complete 14-day window ending {request.as_of_date} for {request.city} "
                f"(missing data in the window). Latest usable as-of date: {latest}.")
        i = int(ds.dates.get_loc(as_of))
        preds = {}
        for kind in self._kinds(request.city, request.horizon.value):
            obj = self._load(request.city, kind)
            if obj is not None:
                preds[kind] = self._predict_one(kind, obj, ds, i, h)
        if not preds:
            raise ModelNotFoundError(f"No v2 '{self._mode}' models for '{request.city}'. Train them first.")
        return ForecastResult(
            city=request.city, horizon=request.horizon,
            predicted_mw=round(float(np.mean(list(preds.values()))), 3),
            as_of_date=request.as_of_date, target_date=request.as_of_date + timedelta(days=h),
            model_version=self.model_version(request.city, request.horizon.value), confidence_interval_mw=None)

    def predict(self, request: ForecastRequest) -> ForecastResult:
        with self._lock:
            return self._predict_on(self._dataset(request.city), request)

    def forecast_with_weather(self, city: str, as_of_date: date, horizon: ForecastHorizon, transform) -> ForecastResult:
        """What-if forecast: `transform(daily_df) -> daily_df` edits the weather columns (never demand),
        the SAME models then forecast from the edited inputs. Nothing is cached or persisted, so a
        scenario can never leak into normal forecasts."""
        c = self._c
        with self._lock:
            df = transform(c.load_daily(city, c.DATA_DIR).copy())
            ds = c.build_dataset(city, c.DATA_DIR, for_inference=True, df=df)
            return self._predict_on(ds, ForecastRequest(city, horizon, as_of_date))