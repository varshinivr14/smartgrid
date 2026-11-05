"""
DAILY LIVE LOOP: fetch newest official demand -> update data -> forecast
tomorrow and next week -> log the forecasts -> score earlier forecasts whose
target day has now happened.

The log (ml-training/results_v2/live_forecast_log.csv) is APPEND-ONLY. A
forecast is logged only if its target date is strictly AFTER the latest actual
in the data, so every logged row is a genuine prospective forecast made before
the answer was known. Re-running the script the same day adds nothing (it is
idempotent), so it is safe to schedule it more than once a day.

Keep this file in the project root (folder containing ml-training, psp_xls, ...) and use
the BACKEND virtual environment (TensorFlow needed for the LSTM):
    python live_update.py                  # full daily cycle
    python live_update.py --skip-download  # reuse files already downloaded
    python live_update.py --score-only     # just rescore the existing log

Steps (each is reported; a failed step does not stop later ones):
  1 fetch_grid_india_psp.py   download recent daily reports
  2 parse_psp_states.py       -> psp_state_daily.csv
  3 ingest_nldc_psp.py        append new days to ml-training/data/processed
  4 update_weather.py         extend ml-training/data/raw/weather_*.csv
  5 forecast + log            v2 GBT + LSTM, written to the log
  6 score                     compare logged forecasts with actuals
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = ["Delhi", "Mumbai", "Pune", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad"]
HORIZONS = ("next_day", "next_week")
MODELS = ("persistence", "gbt", "lstm", "avg", "policy")
# Model-selection policy chosen from the offline test table (compare_models.py):
#   next_day  -> GBT;   next_week -> average of GBT and LSTM, except GBT alone for Mumbai and Pune.
# It was picked by looking at that test period, so the LIVE score of the "policy"
# column is its honest out-of-sample check. The log keeps every model's forecast,
# so the policy can be changed later without touching the log.
GBT_ONLY_NEXT_WEEK = {"Mumbai", "Pune"}


def policy_pred(city: str, horizon: str, gbt, avg):
    if horizon == "next_day":
        return gbt if pd.notna(gbt) else avg
    return gbt if (city in GBT_ONLY_NEXT_WEEK and pd.notna(gbt)) else avg
LOG_COLS = ["made_at", "city", "as_of", "horizon", "target_date", "today_mw", "gbt", "lstm", "avg"]


# ------------------------------------------------------------------ pure logic
def last_actual_dates(processed_dir: Path, cities=CITIES) -> dict[str, pd.Timestamp]:
    out = {}
    for c in cities:
        s = pd.read_csv(processed_dir / f"{c.lower()}.csv", index_col="date", parse_dates=True)["total_demand_mw"]
        out[c] = s[s > 0].dropna().index.max()
    return out


def append_forecasts(log_path: Path, results: list[dict], last_actual: dict, made_at: str | None = None):
    """Append only NEW, genuinely prospective forecasts. Returns (added, duplicates, hindsight)."""
    made_at = made_at or datetime.now().isoformat(timespec="seconds")
    existing = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame(columns=LOG_COLS)
    seen = set(zip(existing["city"], existing["as_of"].astype(str), existing["horizon"]))
    rows, dup, hind = [], 0, 0
    for r in results:
        for h in HORIZONS:
            v = r[h]
            key = (r["city"], r["as_of"], h)
            if key in seen:
                dup += 1
                continue
            if pd.Timestamp(v["target_date"]) <= last_actual[r["city"]]:
                hind += 1           # target already known -> would be hindsight, not a live forecast
                continue
            rows.append({"made_at": made_at, "city": r["city"], "as_of": r["as_of"], "horizon": h,
                         "target_date": v["target_date"], "today_mw": r["today_mw"],
                         "gbt": v.get("gbt", np.nan), "lstm": v.get("lstm", np.nan), "avg": v["avg"]})
    if rows:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=LOG_COLS).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    return len(rows), dup, hind


def load_actuals(processed_dir: Path, cities=CITIES) -> dict[str, pd.Series]:
    out = {}
    for c in cities:
        s = pd.read_csv(processed_dir / f"{c.lower()}.csv", index_col="date", parse_dates=True)["total_demand_mw"]
        out[c] = s[s > 0].dropna()
    return out


def score_log(log_path: Path, actuals: dict[str, pd.Series]) -> pd.DataFrame:
    log = pd.read_csv(log_path, parse_dates=["target_date"])
    rows = []
    for r in log.itertuples():
        a = actuals.get(r.city, pd.Series(dtype=float))
        if r.target_date not in a.index:
            continue
        actual = float(a[r.target_date])
        preds = {"persistence": r.today_mw, "gbt": r.gbt, "lstm": r.lstm, "avg": r.avg,
                 "policy": policy_pred(r.city, r.horizon, r.gbt, r.avg)}
        row = {"city": r.city, "horizon": r.horizon, "as_of": r.as_of, "target_date": r.target_date.date().isoformat(),
               "actual_mw": actual}
        for m, p in preds.items():
            row[f"{m}_pred"] = p
            row[f"{m}_abs_err"] = abs(p - actual) if pd.notna(p) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(scored: pd.DataFrame, exclude=("Pune",)) -> pd.DataFrame:
    """Overall per horizon. Pune is excluded by default: it is a scaled copy of Mumbai."""
    s = scored[~scored["city"].isin(exclude)]
    out = []
    for h in HORIZONS:
        g = s[s["horizon"] == h]
        if g.empty:
            continue
        row = {"horizon": h, "n": len(g)}
        pmae = g["persistence_abs_err"].mean()
        for m in MODELS:
            e = g[f"{m}_abs_err"]
            if e.notna().sum() == 0:
                continue
            row[f"{m}_MAE"] = e.mean()
            row[f"{m}_MAPE%"] = float((e / g["actual_mw"])[e.notna()].mean() * 100)
            if m != "persistence":
                row[f"{m}_skill"] = 1 - e.mean() / pmae
                row[f"{m}_win%"] = float((e < g["persistence_abs_err"])[e.notna()].mean() * 100)
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ orchestration
def run_step(name: str, cmd: list[str], cwd: Path) -> bool:
    print(f"\n--- {name} ---", flush=True)
    try:
        r = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    except Exception as e:  # noqa: BLE001
        print(f"[FAILED] {name}: {e}")
        return False
    tail = "\n".join((r.stdout or "").strip().splitlines()[-6:])
    if tail:
        print(tail)
    if r.returncode != 0:
        print(f"[FAILED] {name} (exit {r.returncode}): {(r.stderr or '').strip().splitlines()[-1:]}")
        return False
    return True


def make_forecasts(root: Path, mode: str) -> list[dict]:
    sys.path.insert(0, str(root / "ml-training" / "v2"))
    import predict as v2predict  # your v2 serving code (same features as training)
    results = []
    for city in CITIES:
        try:
            results.append(v2predict.forecast(city, mode=mode))
        except Exception as e:  # noqa: BLE001
            print(f"  [{city}] no forecast: {e}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent),
                    help="project root (default: the folder containing this script, so scheduled runs work from any cwd)")
    ap.add_argument("--mode", choices=["final", "eval"], default="final")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--include-pune", action="store_true", help="include Pune in the overall score (it duplicates Mumbai)")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    ml = root / "ml-training"
    processed = ml / "data" / "processed"
    log_path = ml / "results_v2" / "live_forecast_log.csv"
    py = sys.executable
    print(f"=== live update {datetime.now():%Y-%m-%d %H:%M} ===")

    if not args.score_only:
        if not args.skip_download:
            start = (date.today() - timedelta(days=10)).strftime("%Y-%m")
            run_step("1 download recent PSP reports",
                     [py, "fetch_grid_india_psp.py", "--start", start, "--out", "psp_xls"], root)
        run_step("2 parse state table", [py, "parse_psp_states.py", "--src", "psp_xls", "--out", "psp_state_daily.csv"], root)
        run_step("3 append to processed demand", [py, str(ml / "scripts" / "ingest_nldc_psp.py"),
                                                 "--psp-csv", "psp_state_daily.csv"], root)
        run_step("4 extend weather", [py, str(ml / "scripts" / "update_weather.py")], root)

        print("\n--- 5 forecast + log ---", flush=True)
        results = make_forecasts(root, args.mode)
        if results:
            added, dup, hind = append_forecasts(log_path, results, last_actual_dates(processed))
            print(f"Logged {added} new forecast(s); {dup} already logged; {hind} skipped (target already known).")
            print(f"{'city':10} {'as_of':11} {'today MW':>9}  {'tomorrow (avg)':>15}  {'+7 days (avg)':>14}")
            for r in results:
                print(f"{r['city']:10} {r['as_of']:11} {r['today_mw']:9.0f}  "
                      f"{r['next_day']['avg']:15.0f}  {r['next_week']['avg']:14.0f}")
        else:
            print("[FAILED] no forecasts produced")

    print("\n--- 6 score logged forecasts against actuals ---")
    if not log_path.exists():
        print("No log yet. Run the full cycle first.")
        return
    scored = score_log(log_path, load_actuals(processed))
    total = len(pd.read_csv(log_path))
    print(f"{total} forecasts logged, {len(scored)} already scorable (target day has real data).")
    if scored.empty:
        print("Nothing to score yet: tomorrow's actual appears once Grid-India publishes it.")
        return
    scored.to_csv(log_path.with_name("live_scored.csv"), index=False)
    summ = summarize(scored, exclude=() if args.include_pune else ("Pune",))
    pd.set_option("display.width", 250)
    show = ["horizon", "n"] + [f"{m}_MAPE%" for m in MODELS if f"{m}_MAPE%" in summ] + \
           [c for c in ("policy_skill", "policy_win%") if c in summ]
    print(summ[show].round(2).to_string(index=False))
    n_min = int(summ["n"].min())
    if n_min < 30:
        print(f"\nNote: only {n_min} scored forecasts in the smallest horizon. Treat this as a preview; "
              f"aim for 30+ before quoting a number.")
    print("(skill = 1 - MAE/persistence MAE; win% = share of forecasts closer to the truth than persistence)")


if __name__ == "__main__":
    main()