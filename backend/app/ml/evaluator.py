"""
Evaluation utilities used by:
  - trainer.py (compute_metrics — the same function, no longer duplicated
    inline as it was in the first version of trainer.py)
  - a future analytics/reports endpoint (get_loss_curve,
    get_actual_vs_predicted) — the spec's Analytics module asks for
    "Prediction Accuracy" and "Actual vs Predicted" charts, and a report
    endpoint needs the same underlying data, just formatted differently
    (JSON for the API, a table for the PDF/Excel/CSV generators in
    infrastructure/reports/).

get_actual_vs_predicted re-runs prediction over the TEST split only (the
same chronological holdout trainer.py evaluated on) — never over
train/val, which would show an artificially good-looking fit and
misrepresent the model's real accuracy on unseen dates. This mirrors why
trainer.py itself only reports metrics computed on the test split.

*** FIX (see project history): build_supervised_windows() was extended
from a 4-tuple to a 5-tuple return (X, y_next_day_delta, y_next_week_delta,
anchors, window_end_dates) as part of the delta-target fix documented in
feature_engineering.py's module docstring -- "this return signature grew
by one array (anchors) vs. the original version -- update every call
site." This file's get_actual_vs_predicted was never updated when that
change landed, and crashed with "too many values to unpack (expected 4)"
on every call. That part is fixed by unpacking 5 values below.

A second, subtler issue: y_true is always correctly reconstructed as
anchor + delta, since it's computed fresh from real data on every call.
But the MODEL'S OWN prediction cannot be blindly reconstructed the same
way -- checked via check_scaler_type.py against all 5 currently-promoted
LSTM artifacts (Ahmedabad, Chennai, Hyderabad, Kolkata, Mumbai), and
EVERY one turned out to be an ABSOLUTE-LEVEL scaler (pre delta-target-fix),
despite feature_engineering.py and trainer.py having since moved to the
delta convention. Blindly adding the anchor to these models' output
double-counted it -- visible as the "Actual vs Predicted" chart showing
predictions ~1.5-2x too high, tracking the actual curve's shape almost
exactly but offset multiplicatively (the same failure signature
quantum_optimization/scripts/forecast_to_dispatch.py's docstring already
documents for its own version of this exact bug). Now uses
preprocessing.reconstruct_absolute_prediction, which auto-detects
delta-vs-absolute per model via the scaler's fitted statistics, so this
stays correct for both currently-deployed (absolute-level) artifacts and
any future retrain (which WILL produce delta-based scalers, per the
now-fixed trainer.py). ***
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from . import feature_engineering as fe
from . import model_registry
from . import preprocessing as pp
from .interfaces import ForecastHorizon
from .model_registry import ModelNotFoundError

# Re-exported so callers don't need to import trainer.py just for the
# split boundaries — evaluator.py depending on trainer.py (rather than
# the reverse) would risk a circular import once trainer.py starts
# calling evaluator.compute_metrics instead of its own inline copy.
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15


# ---------------------------------------------------------------------------
# Metrics — the canonical version; trainer.py imports this instead of
# keeping its own copy.
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE, RMSE, MAPE in real MW (post inverse-transform). MAPE guards
    against near-zero actual-demand rows (defensive; city-level total
    demand is never realistically near zero, but never trust that
    blindly)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    errors = y_pred - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    nonzero = np.abs(y_true) > 1e-6
    mape = float(np.mean(np.abs(errors[nonzero] / y_true[nonzero])) * 100) if nonzero.sum() else float("nan")
    return {"mae_mw": round(mae, 3), "rmse_mw": round(rmse, 3), "mape_pct": round(mape, 3)}


def _time_based_split_indices(n: int, train_frac: float = TRAIN_FRAC, val_frac: float = VAL_FRAC) -> tuple[int, int]:
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return train_end, val_end


# ---------------------------------------------------------------------------
# Loss curve — reads what trainer.py already saved, no retraining needed.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LossCurvePoint:
    epoch: int
    loss: float
    val_loss: float
    next_day_loss: float | None
    next_day_val_loss: float | None
    next_week_loss: float | None
    next_week_val_loss: float | None


def get_loss_curve(city: str, version: str | None = None) -> list[LossCurvePoint]:
    """
    Reads training_history.csv from the given version's artifact
    directory (or the currently-promoted version if none given). Returns
    one point per epoch — chart-ready, no retraining.
    """
    version = version or model_registry.current_version(city)
    history_path = model_registry.paths_for(city, version).version_dir / "training_history.csv"
    if not history_path.exists():
        raise FileNotFoundError(
            f"No training_history.csv for {city} version {version} — was this "
            f"version trained by trainer.py (not the offline ml-training script)?"
        )

    df = pd.read_csv(history_path, index_col="epoch")
    points = []
    for epoch, row in df.iterrows():
        points.append(LossCurvePoint(
            epoch=int(epoch),
            loss=float(row.get("loss", float("nan"))),
            val_loss=float(row.get("val_loss", float("nan"))),
            next_day_loss=float(row["next_day_loss"]) if "next_day_loss" in row else None,
            next_day_val_loss=float(row["val_next_day_loss"]) if "val_next_day_loss" in row else None,
            next_week_loss=float(row["next_week_loss"]) if "next_week_loss" in row else None,
            next_week_val_loss=float(row["val_next_week_loss"]) if "val_next_week_loss" in row else None,
        ))
    return points


# ---------------------------------------------------------------------------
# Actual vs. predicted — re-runs prediction over the TEST split only.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ActualVsPredictedPoint:
    date: str  # target date (ISO), i.e. the date being predicted, not the window-end date
    actual_mw: float
    predicted_mw: float


def get_actual_vs_predicted(
    city: str,
    data_dir: Path,
    horizon: ForecastHorizon,
    version: str | None = None,
    lookback: int = fe.LOOKBACK_DAYS,
) -> list[ActualVsPredictedPoint]:
    """
    Rebuilds the same test-split windows trainer.py evaluated the model
    on, runs the promoted (or specified) model's predictions over them,
    and pairs each with its real actual value — for the "Actual vs
    Predicted" chart in the Analytics module.

    Deliberately does NOT reuse a cached in-memory model (unlike
    lstm_model.LSTMForecaster) — this is an occasional analytics/reporting
    call, not a hot prediction path, so simplicity here is worth more than
    the caching complexity that'd add.
    """
    version = version or model_registry.current_version(city)
    paths = model_registry.paths_for(city, version)

    df = fe.load_city_dataset(city, data_dir)
    df = fe.add_lag_features(df)
    feature_cols = list(joblib.load(paths.feature_columns_path))

    # build_supervised_windows returns a 5-tuple: X, y_next_day_delta,
    # y_next_week_delta, anchors, window_end_dates -- see module docstring.
    X, y_day_delta, y_week_delta, anchors, dates = fe.build_supervised_windows(
        df, feature_cols, lookback=lookback
    )
    if len(X) == 0:
        raise ValueError(f"No usable windows for {city} — cannot compute actual-vs-predicted.")

    train_end, val_end = _time_based_split_indices(len(X))
    X_te = X[val_end:]
    y_day_delta_te = y_day_delta[val_end:]
    y_week_delta_te = y_week_delta[val_end:]
    anchors_te = anchors[val_end:]
    dates_te = dates[val_end:]  # these are WINDOW-END dates, not target dates

    model = keras.models.load_model(paths.model_path)
    feature_scaler = joblib.load(paths.feature_scaler_path)
    day_scaler = joblib.load(paths.next_day_scaler_path)
    week_scaler = joblib.load(paths.next_week_scaler_path)

    X_te_s = pp.apply_feature_scaler(feature_scaler, X_te)
    preds = model.predict(X_te_s, verbose=0)

    if horizon == ForecastHorizon.NEXT_DAY:
        y_true_delta = y_day_delta_te
        scaler = day_scaler
        raw_preds = preds["next_day"]
        offset_days = 1
    elif horizon == ForecastHorizon.NEXT_WEEK:
        y_true_delta = y_week_delta_te
        scaler = week_scaler
        raw_preds = preds["next_week"]
        offset_days = 7
    else:
        raise ValueError(f"Unsupported horizon: {horizon}")

    # y_true is always correctly reconstructed -- it comes fresh from real
    # data every call, via build_supervised_windows, which unconditionally
    # returns deltas. Only the MODEL'S OWN output needs era-detection,
    # since we don't control (or necessarily know) which era's scaler
    # convention the currently-promoted artifact was trained under -- see
    # preprocessing.reconstruct_absolute_prediction's docstring.
    y_actual = anchors_te + y_true_delta
    y_pred = np.array([
        pp.reconstruct_absolute_prediction(scaler, raw_preds[i], anchors_te[i])
        for i in range(len(anchors_te))
    ])

    target_dates = pd.to_datetime(dates_te) + pd.Timedelta(days=offset_days)

    return [
        ActualVsPredictedPoint(
            date=target_dates[i].date().isoformat(),
            actual_mw=round(float(y_actual[i]), 3),
            predicted_mw=round(float(y_pred[i]), 3),
        )
        for i in range(len(y_actual))
    ]