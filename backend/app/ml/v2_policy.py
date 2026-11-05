"""Single place for the v2 model-selection policy and project paths.
Policy comes from the offline test table (compare_models.py) and is re-checked live by
live_update.py's scorecard:
    next_day  -> GBT
    next_week -> average of GBT and LSTM, except GBT alone for Mumbai and Pune
              (there the LSTM alone lost to persistence)."""
import os
from pathlib import Path

# repo_root/backend/app/ml/v2_policy.py -> parents[3] is the repo root. Override with SMARTGRID_ML_DIR.
ML_TRAINING_DIR = Path(os.environ.get("SMARTGRID_ML_DIR", Path(__file__).resolve().parents[3] / "ml-training"))
RESULTS_DIR = ML_TRAINING_DIR / "results_v2"
GBT_ONLY_NEXT_WEEK = {"Mumbai", "Pune"}


def policy_choice(city: str, horizon: str) -> str:
    """'gbt' or 'avg'."""
    if horizon == "next_day":
        return "gbt"
    return "gbt" if city in GBT_ONLY_NEXT_WEEK else "avg"