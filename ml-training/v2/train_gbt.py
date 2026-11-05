"""
Gradient-boosted trees (scikit-learn HistGradientBoosting) per city, one model
per horizon (next_day, next_week), predicting the RELATIVE change from today.

  python train_gbt.py                      # mode=eval: train on train split, pick #trees on
                                           #   val, report honest TEST metrics vs baselines
  python train_gbt.py --mode final         # refit on ALL data (needs a prior eval run) -> production model
  python train_gbt.py --cities Delhi Pune

Trees are chosen on the chronological validation split (not sklearn's random
early-stopping split, which would leak the future into the past).
"""
import argparse
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from common import (CITIES, DATA_DIR, MODELS_DIR, RESULTS_DIR, build_dataset, chrono_split,
                    print_summary, save_test_preds, summary_rows)


def make(n_iter: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_iter=n_iter,
                                         max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
                                         early_stopping=False, random_state=0)


def pick_iter(Xtr, ytr, Xva, yva, max_iter=800):
    m = make(max_iter).fit(Xtr, ytr)
    errs = [np.mean(np.abs(p - yva)) for p in m.staged_predict(Xva)]
    return int(np.argmin(errs)) + 1


def run_city(city: str, mode: str, data_dir):
    ds = build_dataset(city, data_dir)
    tr, va, te = chrono_split(len(ds.dates))
    X = ds.X_tab.to_numpy(dtype=np.float32)               # NaN handled natively by the trees
    r = {1: ds.rel_targets()[0], 7: ds.rel_targets()[1]}
    out = MODELS_DIR / city.lower() / f"gbt_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(city=city, mode=mode, trained_at=datetime.now().isoformat(timespec="seconds"),
                features=list(ds.X_tab.columns), data_range=[str(ds.dates[0].date()), str(ds.dates[-1].date())],
                n_rows=int(len(ds.dates)), best_iter={})
    rows, preds = [], {}
    for h in (1, 7):
        if mode == "eval":
            best = pick_iter(X[tr], r[h][tr], X[va], r[h][va])
            model = make(best).fit(X[tr], r[h][tr])
            preds[h] = ds.anchor[te] * (1 + model.predict(X[te]))
        else:
            prev = json.loads((MODELS_DIR / city.lower() / "gbt_eval" / "meta.json").read_text())
            best = int(prev["best_iter"][str(h)] * 1.1) + 1   # a bit more data -> a few more trees
            model = make(best).fit(X, r[h])
        meta["best_iter"][str(h)] = best
        joblib.dump(model, out / f"next_{'day' if h == 1 else 'week'}.joblib")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    if mode == "eval":
        rows = summary_rows("gbt", ds, te, preds[1], preds[7])
        save_test_preds("gbt", ds, te, preds[1], preds[7])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "final"], default="eval")
    ap.add_argument("--cities", nargs="*", default=CITIES)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    a = ap.parse_args()
    all_rows = []
    for city in a.cities:
        print(f"[{city}] gbt {a.mode} ...", flush=True)
        all_rows += run_city(city, a.mode, __import__("pathlib").Path(a.data_dir))
    if all_rows:
        RESULTS_DIR.mkdir(exist_ok=True)
        pd.DataFrame(all_rows).to_csv(RESULTS_DIR / "gbt_eval_summary.csv", index=False)
        print(); print_summary(all_rows)
    else:
        print("Final models saved to", MODELS_DIR)


if __name__ == "__main__":
    main()