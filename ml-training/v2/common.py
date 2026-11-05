"""
Shared data / feature / split / metric code for the v2 pipeline (GBT + LSTM).
Both models call build_dataset(), so they see IDENTICAL rows, features and
splits, and their test metrics are directly comparable.

Design (lessons from the first backtest, where the LSTM lost to persistence):
  * TARGET = relative change from today's demand:  r_h = y(t+h)/y(t) - 1,
    prediction = y(t) * (1 + r_hat). The model only has to learn the CHANGE, and
    it is scale-free, so demand growth/drift over 13 years does not break it.
  * All demand features are ratios to y(t) (lags, rolling means, window values).
  * Target-day calendar (weekday / holiday / festival of t+1 and t+7) is an
    input: it is known in advance and is the main driver of day-to-day change.
  * Only data up to the as-of day t is used (no look-ahead). Weather is observed
    weather up to t, not tomorrow's weather.
  * Gap-safe: the series is re-indexed to a strict daily calendar; any row whose
    14-day window or targets touch a missing day is dropped, never filled.
  * Chronological 70/15/15 split with a 7-row purge between splits.
  * Baselines: persistence (y_t) and, for next-day, same-weekday-last-week
    (y_{t-6}). For next-week the target is the same weekday as t, so
    persistence already IS same-weekday-last-week.

Run `python common.py` for a data audit.
"""
from __future__ import annotations

import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))   # silences joblib's Windows core-count warning

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent            # ml-training/
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models_v2"
RESULTS_DIR = ROOT / "results_v2"

CITIES = ["Delhi", "Mumbai", "Pune", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad"]
WEATHER_COLS = ["temperature_c", "humidity_pct", "wind_speed_kmph", "solar_irradiance", "precipitation_mm"]
FESTIVAL_KEYWORDS = ["Diwali", "Holi", "Dussehra", "Eid", "Christmas", "Navratri", "Durga Puja"]
# Days known to be bad source reports, treated as MISSING (never filled). The same two dates are
# wrong across the southern states (Chennai reads 0 MW); found by `python common.py`'s audit.
EXCLUDE_DAYS = {c: ["2017-06-02", "2017-06-03"] for c in ("Chennai", "Bangalore", "Hyderabad")}
LOOKBACK = 14
PURGE = 7
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15


# ---------------------------------------------------------------- loading
def load_daily(city: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    demand = pd.read_csv(data_dir / "processed" / f"{city.lower()}.csv", index_col="date",
                         parse_dates=True)[["total_demand_mw"]]
    weather = pd.read_csv(data_dir / "raw" / f"weather_{city.lower()}.csv", index_col="date",
                          parse_dates=True)[WEATHER_COLS]
    df = demand.join(weather, how="inner").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.asfreq("D")                                   # explicit NaN rows for missing days
    excl = [pd.Timestamp(x) for x in EXCLUDE_DAYS.get(city, []) if pd.Timestamp(x) in df.index]
    if excl:
        df.loc[excl, "total_demand_mw"] = np.nan
    bad = df.index[df["total_demand_mw"] <= 0]            # a city can't have <=0 demand: bad/partial report
    if len(bad):
        print(f"[data] {city}: {len(bad)} day(s) with non-positive demand treated as MISSING: "
              f"{[str(d.date()) for d in bad[:8]]}")
        df.loc[bad, "total_demand_mw"] = np.nan
    return df


def _calendar(ext_index: pd.DatetimeIndex) -> dict:
    import holidays
    ih = holidays.country_holidays("IN", years=sorted(set(ext_index.year)))
    names = [ih.get(d.date()) or "" for d in ext_index]
    dow = ext_index.dayofweek.to_numpy()
    return dict(
        dow=dow, month=ext_index.month.to_numpy(),
        hol=np.array([n != "" for n in names], dtype=float),
        fest=np.array([any(k in n for k in FESTIVAL_KEYWORDS) for n in names], dtype=float),
        weekend=(dow >= 5).astype(float),
    )


def _cyc(x, period):
    a = 2 * np.pi * np.asarray(x, dtype=float) / period
    return np.sin(a), np.cos(a)


# ---------------------------------------------------------------- dataset
@dataclass
class Dataset:
    city: str
    dates: pd.DatetimeIndex      # as-of dates (t)
    anchor: np.ndarray           # y(t)
    y1: np.ndarray               # y(t+1)  (NaN when for_inference)
    y7: np.ndarray               # y(t+7)
    seasonal1: np.ndarray        # y(t-6): same weekday as t+1, one week earlier
    X_tab: pd.DataFrame          # tabular features for GBT
    X_seq: np.ndarray            # (n, lookback, F) for LSTM; col 0 = demand/y(t)
    X_cal: np.ndarray            # (n, 10) target-day calendar for LSTM
    seq_names: list

    def rel_targets(self):
        return self.y1 / self.anchor - 1, self.y7 / self.anchor - 1


def build_dataset(city: str, data_dir: Path = DATA_DIR, lookback: int = LOOKBACK,
                  for_inference: bool = False, df: pd.DataFrame | None = None) -> Dataset:
    """`df` (optional): an already-loaded daily frame, e.g. with edited weather for what-if scenarios."""
    df = load_daily(city, data_dir) if df is None else df
    T, idx = len(df), df.index
    d = df["total_demand_mw"]
    cal = _calendar(pd.date_range(idx[0], periods=T + 8, freq="D"))
    c = lambda k, off=0: cal[k][off:off + T]             # noqa: E731  calendar of day t+off

    f = {}
    for k in range(1, 14):
        f[f"rel_lag_{k}"] = d.shift(k) / d
    for n in (7, 14, 28):
        f[f"rel_mean_{n}"] = d.rolling(n).mean() / d
    f["rel_std_7"] = d.rolling(7).std() / d
    f["yoy_364"] = d.shift(364) / d                       # same weekday last year
    f["trend_28_91"] = d.rolling(28).mean() / d.rolling(91).mean()
    w = df[WEATHER_COLS]
    t_ = w["temperature_c"]
    f.update(temp=t_, temp_mean3=t_.rolling(3).mean(), temp_mean7=t_.rolling(7).mean(), temp_d1=t_ - t_.shift(1),
             humidity=w["humidity_pct"], wind=w["wind_speed_kmph"], solar=w["solar_irradiance"],
             precip=w["precipitation_mm"], precip_sum3=w["precipitation_mm"].rolling(3).sum())
    f["dow"], f["month"] = c("dow"), c("month")
    f["doy_sin"], f["doy_cos"] = _cyc(idx.dayofyear, 365.25)
    f["is_holiday"], f["is_festival"] = c("hol"), c("fest")
    for h in (1, 7):
        f[f"tgt{h}_dow"], f[f"tgt{h}_holiday"] = c("dow", h), c("hol", h)
        f[f"tgt{h}_festival"], f[f"tgt{h}_weekend"] = c("fest", h), c("weekend", h)
    tab = pd.DataFrame(f, index=idx)

    dsin, dcos = _cyc(c("dow"), 7)
    msin, mcos = _cyc(c("month"), 12)
    D = np.column_stack([d.to_numpy(), w.to_numpy(), dsin, dcos, msin, mcos, c("hol"), c("fest")]).astype(float)
    seq_names = ["rel_demand"] + WEATHER_COLS + ["dow_sin", "dow_cos", "month_sin", "month_cos",
                                                  "is_holiday", "is_festival"]
    Xs = np.full((T, lookback, D.shape[1]), np.nan)
    if T >= lookback:
        win = np.lib.stride_tricks.sliding_window_view(D, lookback, axis=0)   # (T-L+1, F, L)
        Xs[lookback - 1:] = np.transpose(win, (0, 2, 1))
    anchor = d.to_numpy()
    Xs[:, :, 0] = Xs[:, :, 0] / anchor[:, None]

    tc = []
    for h in (1, 7):
        s, co = _cyc(c("dow", h), 7)
        tc += [s, co, c("hol", h), c("fest", h), c("weekend", h)]
    X_cal = np.column_stack(tc)

    y1, y7, sea1 = d.shift(-1).to_numpy(), d.shift(-7).to_numpy(), d.shift(6).to_numpy()
    ok = np.isfinite(Xs).all(axis=(1, 2)) & np.isfinite(anchor) & np.isfinite(sea1)
    if not for_inference:
        ok &= np.isfinite(y1) & np.isfinite(y7)
    return Dataset(city, idx[ok], anchor[ok], y1[ok], y7[ok], sea1[ok], tab.loc[ok],
                   Xs[ok], X_cal[ok], seq_names)


def chrono_split(n: int, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC, purge=PURGE):
    tr_end, va_end = int(n * train_frac), int(n * (train_frac + val_frac))
    return np.arange(0, tr_end), np.arange(tr_end + purge, va_end), np.arange(va_end + purge, n)


# ---------------------------------------------------------------- metrics
def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mape": float(100 * np.mean(np.abs(e / y)))}


def summary_rows(model: str, ds: Dataset, idx, p1, p7) -> list[dict]:
    """One row per horizon: model vs persistence vs (next-day only) same-weekday-last-week."""
    rows = []
    for h, y, p in ((1, ds.y1[idx], p1), (7, ds.y7[idx], p7)):
        m = metrics(y, p)
        per = metrics(y, ds.anchor[idx])
        sea = metrics(y, ds.seasonal1[idx]) if h == 1 else per
        best = min(per["mae"], sea["mae"])
        rows.append(dict(city=ds.city, model=model, horizon=f"next_{'day' if h == 1 else 'week'}",
                         n_test=len(idx), test_start=str(ds.dates[idx[0]].date()), test_end=str(ds.dates[idx[-1]].date()),
                         mae=m["mae"], mape=m["mape"], rmse=m["rmse"],
                         persist_mae=per["mae"], persist_mape=per["mape"],
                         seasonal_mae=sea["mae"], seasonal_mape=sea["mape"],
                         skill_vs_best_baseline=1 - m["mae"] / best, beats_baselines=m["mae"] < best))
    return rows


def save_test_preds(model: str, ds: Dataset, idx, p1, p7) -> None:
    out = RESULTS_DIR / "preds"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"as_of": ds.dates[idx], "y1": ds.y1[idx], "y7": ds.y7[idx], "p1": p1, "p7": p7,
                  "persist": ds.anchor[idx], "seasonal1": ds.seasonal1[idx]}
                 ).to_csv(out / f"{ds.city.lower()}_{model}.csv", index=False)


def print_summary(rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    cols = ["city", "horizon", "n_test", "mae", "mape", "persist_mae", "persist_mape",
            "seasonal_mae", "skill_vs_best_baseline", "beats_baselines"]
    print(df[cols].round(3).to_string(index=False))


# ---------------------------------------------------------------- audit
def audit(data_dir: Path = DATA_DIR) -> None:
    print(f"{'city':10} {'range':25} {'days':>5} {'missing':>7} {'usable':>6}   train / val / test (as-of dates)")
    series = {}
    for city in CITIES:
        df = load_daily(city, data_dir)
        ds = build_dataset(city, data_dir)
        tr, va, te = chrono_split(len(ds.dates))
        series[city] = df["total_demand_mw"]
        fmt = lambda i: f"{ds.dates[i[0]].date()}..{ds.dates[i[-1]].date()}"   # noqa: E731
        print(f"{city:10} {str(df.index.min().date())+'..'+str(df.index.max().date()):25} "
              f"{df['total_demand_mw'].notna().sum():5d} {int(df['total_demand_mw'].isna().sum()):7d} {len(ds.dates):6d}   "
              f"{fmt(tr)} / {fmt(va)} / {fmt(te)}")
        s = df["total_demand_mw"]
        med = s.rolling(29, center=True, min_periods=15).median()
        sus = s.index[((s / med) < 0.5) | ((s / med) > 1.6)]
        if len(sus):
            print(f"    ^ {city}: {len(sus)} suspicious day(s) (<50% or >160% of local median): "
                  f"{[str(d.date()) for d in sus[:8]]}")
    r = series["Mumbai"].corr(series["Pune"])
    print(f"\nMumbai vs Pune demand correlation: {r:.4f}  (>0.999 means Pune is just a scaled copy of Mumbai: "
          f"both are population shares of Maharashtra)")


if __name__ == "__main__":
    audit()