"""
Checks that the NEW official data (psp_state_daily.csv) lines up with your
ORIGINAL training CSV on the days where they overlap, BEFORE you join them.

It answers two questions per state:
  1. Same units/values?  (energy in MU per day)
  2. Same dates?  It tries shifting the new series by -2..+2 days and reports
     which shift matches best, so a silent one-day offset is caught.

Usage (from the folder containing psp_state_daily.csv):
    python check_alignment.py
    python check_alignment.py --train-csv ml-training\\data\\raw\\Indias_Electricity_Consumption_Dataset.csv

Verdicts:
  ALIGNED      best shift is 0 and typical difference < 1%
  SHIFTED by k best match is the new series moved by k days -> fix dates before joining
  MISMATCH     values differ even at the best shift -> different series/units; do not join
"""
from __future__ import annotations

import argparse

import pandas as pd

STATES = ["Delhi", "Maharashtra", "Karnataka", "Telangana", "Tamil Nadu", "West Bengal", "Gujarat"]


def load_train(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Dates"] = pd.to_datetime(df["Dates"], errors="coerce", dayfirst=False)  # same parsing as the pipeline
    df = df.dropna(subset=["Dates"]).set_index("Dates").sort_index()
    missing = [s for s in STATES if s not in df.columns]
    if missing:
        raise SystemExit(f"Training CSV is missing state columns {missing}. Columns: {list(df.columns)[:20]}")
    return df[STATES].apply(pd.to_numeric, errors="coerce")


def load_new(path: str) -> pd.DataFrame:
    d = pd.read_csv(path, parse_dates=["date"])
    wide = d.pivot_table(index="date", columns="state", values="energy_met_mu", aggfunc="last")
    return wide[[s for s in STATES if s in wide.columns]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-csv", default=r"ml-training\data\raw\Indias_Electricity_Consumption_Dataset.csv")
    ap.add_argument("--psp", default="psp_state_daily.csv")
    args = ap.parse_args()

    train, new = load_train(args.train_csv), load_new(args.psp)
    print(f"Training CSV : {train.index.min().date()} .. {train.index.max().date()}  ({len(train)} rows)")
    print(f"New PSP data : {new.index.min().date()} .. {new.index.max().date()}  ({len(new)} days)")
    overlap = train.index.intersection(new.index)
    print(f"Overlapping days: {len(overlap)}"
          + (f" ({overlap.min().date()} .. {overlap.max().date()})" if len(overlap) else ""))
    if len(overlap) < 5:
        print("Too few overlapping days to check alignment. Download PSP files that overlap the end of the training CSV.")
        return

    print(f"\n{'state':12} {'best shift':>10} {'MAE (MU)':>9} {'rel. err':>9}   verdict")
    for st in STATES:
        results = {}
        for k in (-2, -1, 0, 1, 2):
            shifted = new[st].copy()
            shifted.index = shifted.index + pd.Timedelta(days=k)   # value for day d moved to d+k
            both = pd.concat([train[st], shifted], axis=1, keys=["train", "new"]).dropna()
            both = both[both.index.isin(overlap) | both.index.isin(shifted.index)]
            if len(both) < 5:
                continue
            mae = (both["train"] - both["new"]).abs().mean()
            results[k] = (mae, mae / both["train"].abs().mean(), len(both))
        if not results:
            print(f"{st:12} not enough overlapping values")
            continue
        k_best = min(results, key=lambda k: results[k][0])
        mae, rel, n = results[k_best]
        if rel >= 0.01:
            verdict = "MISMATCH (values differ even at best shift)"
        elif k_best == 0:
            verdict = "ALIGNED"
        else:
            verdict = f"SHIFTED by {k_best:+d} day(s)"
        print(f"{st:12} {k_best:>+10d} {mae:9.2f} {rel:8.2%}   {verdict}  (n={n})")


if __name__ == "__main__":
    main()