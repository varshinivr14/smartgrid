"""
Read-only analytics for the dashboard, computed from files the v2 pipeline already writes:
  results_v2/preds/<city>_{gbt,lstm}.csv  held-out TEST predictions (train_*.py --mode eval)
  results_v2/live_forecast_log.csv         prospective forecasts (live_update.py)
  results_v2/live_scored.csv               those forecasts scored against actuals
Nothing here is fabricated or smoothed: if a file is missing the function says so.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .v2_policy import RESULTS_DIR, policy_choice

HZ = {"next_day": (1, "y1", "p1"), "next_week": (7, "y7", "p7")}


def _preds(city: str, results_dir: Path) -> pd.DataFrame:
    """GBT (+ LSTM when present) test predictions on identical rows."""
    g = results_dir / "preds" / f"{city.lower()}_gbt.csv"
    if not g.exists():
        raise FileNotFoundError(f"No test predictions for '{city}' ({g}). Run train_gbt.py first.")
    df = pd.read_csv(g, parse_dates=["as_of"])
    l = results_dir / "preds" / f"{city.lower()}_lstm.csv"
    if l.exists():
        lf = pd.read_csv(l, parse_dates=["as_of"])[["as_of", "p1", "p7"]].rename(columns={"p1": "l1", "p7": "l7"})
        df = df.merge(lf, on="as_of", how="left")
    for col in ("l1", "l7"):
        if col not in df:
            df[col] = np.nan
    return df


def _policy(city: str, horizon: str, g, l):
    return g if policy_choice(city, horizon) == "gbt" else (g + l) / 2 if l.notna().all() else g


def _m(y, p) -> dict:
    e = np.abs(np.asarray(p, float) - np.asarray(y, float))
    return {"mae": round(float(e.mean()), 2), "mape": round(float(100 * (e / np.asarray(y, float)).mean()), 3)}


def accuracy(city: str, results_dir: Path = RESULTS_DIR) -> dict:
    d = _preds(city, results_dir)
    out = {"city": city, "n_test": len(d), "test_start": str(d.as_of.min().date()), "test_end": str(d.as_of.max().date()),
           "horizons": []}
    for hz, (_, y, p) in HZ.items():
        l = d["l" + p[1]]
        models = {"persistence": _m(d[y], d["persist"]), "gbt": _m(d[y], d[p])}
        if hz == "next_day":
            models["same_weekday_last_week"] = _m(d[y], d["seasonal1"])
        if l.notna().any():
            ok = l.notna()
            models["lstm"] = _m(d.loc[ok, y], l[ok])
        models["chosen"] = _m(d[y], _policy(city, hz, d[p], l))
        out["horizons"].append({"horizon": hz, "chosen_model": "GBT" if policy_choice(city, hz) == "gbt" else "GBT + LSTM average",
                                "models": models,
                                "skill_vs_persistence": round(1 - models["chosen"]["mae"] / models["persistence"]["mae"], 4)})
    return out


def actual_vs_predicted(city: str, horizon: str, results_dir: Path = RESULTS_DIR) -> list[dict]:
    d = _preds(city, results_dir)
    h, y, p = HZ[horizon]
    pred = _policy(city, horizon, d[p], d["l" + p[1]])
    date = (d.as_of + pd.Timedelta(days=h)).dt.strftime("%Y-%m-%d")
    return [{"date": a, "actual_mw": round(float(b), 2), "predicted_mw": round(float(c), 2), "persistence_mw": round(float(e), 2)}
            for a, b, c, e in zip(date, d[y], pred, d["persist"])]


def live_forecasts(results_dir: Path = RESULTS_DIR) -> list[dict]:
    """Latest logged forecast per city & horizon, using the chosen model."""
    path = results_dir / "live_forecast_log.csv"
    if not path.exists():
        return []
    log = pd.read_csv(path).sort_values(["as_of", "made_at"])
    log = log.groupby(["city", "horizon"], as_index=False).tail(1)
    rows = []
    for r in log.itertuples():
        mw = r.gbt if policy_choice(r.city, r.horizon) == "gbt" and pd.notna(r.gbt) else r.avg
        rows.append({"city": r.city, "horizon": r.horizon, "as_of": r.as_of, "target_date": r.target_date,
                     "today_mw": round(float(r.today_mw), 1), "forecast_mw": round(float(mw), 1)})
    return rows


def live_scorecard(results_dir: Path = RESULTS_DIR, exclude=("Pune",), recent: int = 20) -> dict:
    """Prospective accuracy: forecasts made BEFORE the answer was known, scored once it arrived.
    Pune is excluded from the totals by default because it is a scaled copy of Mumbai."""
    logp, scp = results_dir / "live_forecast_log.csv", results_dir / "live_scored.csv"
    logged = len(pd.read_csv(logp)) if logp.exists() else 0
    if not scp.exists() or pd.read_csv(scp).empty:
        return {"logged": logged, "scored": 0, "summary": [], "recent": [],
                "note": "No forecast has been scored yet: a target day is scored once its real demand is published."}
    sc = pd.read_csv(scp)
    s = sc[~sc.city.isin(exclude)]
    summary = []
    for hz, g in s.groupby("horizon"):
        pm = g.persistence_abs_err.mean()
        summary.append({
            "horizon": hz, "n": int(len(g)),
            "chosen_mape": round(float((g.policy_abs_err / g.actual_mw).mean() * 100), 3),
            "persistence_mape": round(float((g.persistence_abs_err / g.actual_mw).mean() * 100), 3),
            "skill_vs_persistence": round(float(1 - g.policy_abs_err.mean() / pm), 4),
            "win_pct": round(float((g.policy_abs_err < g.persistence_abs_err).mean() * 100), 1)})
    n_min = min((x["n"] for x in summary), default=0)
    rec = sc.sort_values("target_date").tail(recent)
    return {"logged": logged, "scored": int(len(sc)), "summary": summary,
            "recent": [{"city": r.city, "horizon": r.horizon, "target_date": r.target_date, "actual_mw": round(r.actual_mw, 1),
                        "forecast_mw": round(r.policy_pred, 1), "persistence_mw": round(r.persistence_pred, 1)} for r in rec.itertuples()],
            "note": None if n_min >= 30 else f"Preview only: {n_min} scored forecasts in the smallest horizon; wait for 30+ before quoting a number."}