"""
LSTM per city (shared encoder, two heads: next_day and next_week), predicting
the RELATIVE change from today. Inputs: a 14-day window (demand as a ratio to
today, weather, calendar) + the target days' calendar (weekday/holiday/festival).
Smaller than the old model (48 units, 1 layer) because there are only ~3k
training rows per city.

  python train_lstm.py --seeds 3                 # eval: early-stop on val, report TEST vs baselines
  python train_lstm.py --mode final --seeds 3    # refit on ALL data for the epoch count found in eval
  python train_lstm.py --cities Delhi --seeds 1 --max-epochs 5     # smoke test

Predictions average over --seeds independently initialised models (cheap and
removes much of the run-to-run noise of small-data LSTMs).
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers

from common import (CITIES, DATA_DIR, MODELS_DIR, RESULTS_DIR, build_dataset, chrono_split,
                    print_summary, save_test_preds, summary_rows)


def build_model(L, F, n_cal):
    seq = keras.Input((L, F), name="seq")
    cal = keras.Input((n_cal,), name="target_cal")
    x = layers.Dropout(0.2)(layers.LSTM(48, name="lstm")(seq))
    c = layers.Dense(8, activation="relu")(cal)
    h = layers.Dropout(0.1)(layers.Dense(32, activation="relu")(layers.Concatenate()([x, c])))
    o1 = layers.Dense(1, name="next_day")(layers.Dense(16, activation="relu")(h))
    o7 = layers.Dense(1, name="next_week")(layers.Dense(16, activation="relu")(h))
    m = keras.Model({"seq": seq, "target_cal": cal}, {"next_day": o1, "next_week": o7})
    m.compile(keras.optimizers.Adam(1e-3), loss={"next_day": keras.losses.Huber(), "next_week": keras.losses.Huber()})
    return m


def fit_one(seed, Xs, Xc, Y, val, epochs):
    keras.utils.set_random_seed(seed)
    model = build_model(Xs.shape[1], Xs.shape[2], Xc.shape[1])
    cbs, vd = [], None
    if val is not None:
        vd = ({"seq": val[0], "target_cal": val[1]}, {"next_day": val[2][:, 0], "next_week": val[2][:, 1]})
        cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
               keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5)]
    hist = model.fit({"seq": Xs, "target_cal": Xc}, {"next_day": Y[:, 0], "next_week": Y[:, 1]},
                     validation_data=vd, epochs=epochs, batch_size=64, shuffle=True, callbacks=cbs, verbose=0)
    best_epoch = int(np.argmin(hist.history["val_loss"])) + 1 if val is not None else epochs
    return model, best_epoch


def predict(models, Xs, Xc):
    outs = [m.predict({"seq": Xs, "target_cal": Xc}, verbose=0) for m in models]
    return (np.mean([o["next_day"].ravel() for o in outs], axis=0),
            np.mean([o["next_week"].ravel() for o in outs], axis=0))


def run_city(city, mode, seeds, max_epochs, data_dir):
    ds = build_dataset(city, data_dir)
    n = len(ds.dates)
    tr, va, te = chrono_split(n)
    fit_idx = tr if mode == "eval" else np.arange(n)       # scalers / training rows
    mu = ds.X_seq[fit_idx].reshape(-1, ds.X_seq.shape[2]).mean(0)
    sd = ds.X_seq[fit_idx].reshape(-1, ds.X_seq.shape[2]).std(0) + 1e-8
    Xs = ((ds.X_seq - mu) / sd).astype(np.float32)
    Xc = ds.X_cal.astype(np.float32)
    R = np.column_stack(ds.rel_targets())
    ymu, ysd = R[fit_idx].mean(0), R[fit_idx].std(0) + 1e-8
    Y = ((R - ymu) / ysd).astype(np.float32)

    out = MODELS_DIR / city.lower() / f"lstm_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    models, best_epochs = [], []
    if mode == "eval":
        for s in range(seeds):
            m, be = fit_one(s, Xs[tr], Xc[tr], Y[tr], (Xs[va], Xc[va], Y[va]), max_epochs)
            models.append(m); best_epochs.append(be)
    else:
        prev = json.loads((MODELS_DIR / city.lower() / "lstm_eval" / "meta.json").read_text())
        epochs = int(np.median(prev["best_epochs"]) * 1.1) + 1
        for s in range(seeds):
            m, _ = fit_one(s, Xs, Xc, Y, None, epochs)
            models.append(m)
        best_epochs = prev["best_epochs"]
    for s, m in enumerate(models):
        m.save(out / f"seed{s}.keras")
    (out / "meta.json").write_text(json.dumps(dict(
        city=city, mode=mode, seeds=seeds, best_epochs=best_epochs, seq_names=ds.seq_names,
        x_mean=mu.tolist(), x_std=sd.tolist(), y_mean=ymu.tolist(), y_std=ysd.tolist(),
        trained_at=datetime.now().isoformat(timespec="seconds"),
        data_range=[str(ds.dates[0].date()), str(ds.dates[-1].date())]), indent=2))

    if mode != "eval":
        return []
    z1, z7 = predict(models, Xs[te], Xc[te])
    p1 = ds.anchor[te] * (1 + z1 * ysd[0] + ymu[0])
    p7 = ds.anchor[te] * (1 + z7 * ysd[1] + ymu[1])
    save_test_preds("lstm", ds, te, p1, p7)
    return summary_rows("lstm", ds, te, p1, p7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["eval", "final"], default="eval")
    ap.add_argument("--cities", nargs="*", default=CITIES)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    a = ap.parse_args()
    rows = []
    for city in a.cities:
        print(f"[{city}] lstm {a.mode} ({a.seeds} seeds) ...", flush=True)
        rows += run_city(city, a.mode, a.seeds, a.max_epochs, Path(a.data_dir))
    if rows:
        RESULTS_DIR.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(RESULTS_DIR / "lstm_eval_summary.csv", index=False)
        print(); print_summary(rows)
    else:
        print("Final models saved to", MODELS_DIR)


if __name__ == "__main__":
    main()