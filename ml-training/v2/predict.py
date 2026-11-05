"""
Serving-side forecasts from the v2 models. Uses common.build_dataset(), the SAME
feature code as training, so there is no train/serve mismatch.

  python predict.py --city Delhi                       # latest as-of date, final models
  python predict.py --all                              # all 8 cities
  python predict.py --city Delhi --as-of 2026-10-01    # historic as-of date
  python predict.py --city Delhi --mode eval           # models trained on the train split only

as_of = the last day with real data; next_day targets as_of+1, next_week as_of+7.
Raises a clear error if the 14-day window ending at as_of has a gap (never fills it).
"""
import argparse
import json
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common import CITIES, DATA_DIR, MODELS_DIR, build_dataset


def _gbt(city, mode, ds, i):
    d = MODELS_DIR / city.lower() / f"gbt_{mode}"
    if not d.exists():
        return None
    X = ds.X_tab.iloc[[i]].to_numpy(dtype=np.float32)
    return {h: float(ds.anchor[i] * (1 + joblib.load(d / f"next_{n}.joblib").predict(X)[0]))
            for h, n in ((1, "day"), (7, "week"))}


def _lstm(city, mode, ds, i):
    d = MODELS_DIR / city.lower() / f"lstm_{mode}"
    if not d.exists():
        return None
    from tensorflow import keras
    meta = json.loads((d / "meta.json").read_text())
    mu, sd = np.array(meta["x_mean"]), np.array(meta["x_std"])
    ymu, ysd = np.array(meta["y_mean"]), np.array(meta["y_std"])
    xs = ((ds.X_seq[[i]] - mu) / sd).astype(np.float32)
    xc = ds.X_cal[[i]].astype(np.float32)
    outs = [keras.models.load_model(d / f"seed{s}.keras").predict({"seq": xs, "target_cal": xc}, verbose=0)
            for s in range(meta["seeds"])]
    z1 = np.mean([o["next_day"].ravel()[0] for o in outs])
    z7 = np.mean([o["next_week"].ravel()[0] for o in outs])
    return {1: float(ds.anchor[i] * (1 + z1 * ysd[0] + ymu[0])), 7: float(ds.anchor[i] * (1 + z7 * ysd[1] + ymu[1]))}


def forecast(city: str, as_of=None, mode: str = "final", data_dir: Path = DATA_DIR) -> dict:
    ds = build_dataset(city, data_dir, for_inference=True)
    if len(ds.dates) == 0:
        raise ValueError(f"{city}: no date has a complete {14}-day window.")
    as_of = pd.Timestamp(as_of) if as_of is not None else ds.dates[-1]
    if as_of not in ds.dates:
        raise ValueError(f"{city}: no complete 14-day window ending {as_of.date()} (gap or missing data). "
                         f"Latest usable as-of date: {ds.dates[-1].date()}.")
    i = int(ds.dates.get_loc(as_of))
    res = {"city": city, "as_of": str(as_of.date()), "today_mw": round(float(ds.anchor[i]), 1), "mode": mode}
    per_model = {"gbt": _gbt(city, mode, ds, i), "lstm": _lstm(city, mode, ds, i)}
    per_model = {k: v for k, v in per_model.items() if v}
    if not per_model:
        raise FileNotFoundError(f"No v2 '{mode}' models for {city} under {MODELS_DIR}. Train first.")
    for h, name in ((1, "next_day"), (7, "next_week")):
        vals = {k: round(v[h], 1) for k, v in per_model.items()}
        vals["avg"] = round(float(np.mean(list(vals.values()))), 1)
        vals["target_date"] = str((as_of + timedelta(days=h)).date())
        res[name] = vals
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--as-of")
    ap.add_argument("--mode", choices=["eval", "final"], default="final")
    a = ap.parse_args()
    cities = CITIES if a.all else [a.city or "Delhi"]
    for c in cities:
        try:
            print(json.dumps(forecast(c, a.as_of, a.mode)))
        except Exception as e:  # noqa: BLE001
            print(f"[{c}] {e}")


if __name__ == "__main__":
    main()