"""
Builds the two results tables for the paper DIRECTLY from your result files, so
no number is typed by hand and impossible values (like an RMSE below the MAE,
which appeared in the old table) cannot slip in.

  Table 1 (forecasting): held-out test metrics of the SERVED model per city and
          horizon, next to the persistence baseline ("tomorrow = today").
          Source: ml-training/results_v2/preds/<city>_gbt.csv (+ _lstm.csv)
          Served model = the policy: next-day GBT; next-week average of GBT and
          LSTM, except GBT alone for Mumbai and Pune.
  Table 2 (optimization): QAOA dispatch results per city.
          Source: optimization_results_all_cities.csv (from run_all_cities_api.py)

Run from the project root:
    python make_paper_tables.py
    python make_paper_tables.py --results-dir ml-training\\results_v2 --qaoa-csv optimization_results_all_cities.csv
Writes paper_table_forecast.csv and paper_table_qaoa.csv, and prints both tables
plus any validity warnings.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = ["Delhi", "Mumbai", "Pune", "Bangalore", "Hyderabad", "Chennai", "Kolkata", "Ahmedabad"]
STATE = {"Delhi": "Delhi", "Mumbai": "Maharashtra", "Pune": "Maharashtra", "Bangalore": "Karnataka",
         "Hyderabad": "Telangana", "Chennai": "Tamil Nadu", "Kolkata": "West Bengal", "Ahmedabad": "Gujarat"}
GBT_ONLY_NEXT_WEEK = {"Mumbai", "Pune"}      # same policy as the API (app/ml/v2_policy.py)
warnings: list[str] = []


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    mae, rmse = float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2)))
    if rmse < mae - 1e-9:
        raise ValueError("RMSE < MAE is mathematically impossible: check the inputs")
    return mae, rmse, float(100 * np.mean(np.abs(e / y)))


def forecast_table(results_dir: Path) -> pd.DataFrame:
    rows = []
    for city in CITIES:
        gp = results_dir / "preds" / f"{city.lower()}_gbt.csv"
        if not gp.exists():
            warnings.append(f"{city}: no held-out predictions found ({gp.name}); skipped")
            continue
        g = pd.read_csv(gp, parse_dates=["as_of"])
        lp = results_dir / "preds" / f"{city.lower()}_lstm.csv"
        lstm = pd.read_csv(lp, parse_dates=["as_of"]).set_index("as_of") if lp.exists() else None
        row = {"City": city, "State": STATE[city], "n_test": len(g),
               "test_start": str(g["as_of"].min().date()), "test_end": str(g["as_of"].max().date())}
        for tag, y, p in (("day", "y1", "p1"), ("week", "y7", "p7")):
            pred = g[p].to_numpy(float)
            model = "GBT"
            if tag == "week" and city not in GBT_ONLY_NEXT_WEEK:
                if lstm is not None:
                    lv = g["as_of"].map(lstm[p]).to_numpy(float)
                    pred = np.where(np.isnan(lv), pred, (pred + lv) / 2)
                    model = "GBT+LSTM"
                else:
                    warnings.append(f"{city}: policy wants GBT+LSTM for next-week but no LSTM predictions exist; used GBT")
            mae, rmse, mape = metrics(g[y], pred)
            pmae, _, pmape = metrics(g[y], g["persist"])
            row.update({f"{tag}_model": model, f"{tag}_MAE_mw": mae, f"{tag}_RMSE_mw": rmse, f"{tag}_MAPE_%": mape,
                        f"{tag}_persist_MAPE_%": pmape, f"{tag}_skill_vs_persist_%": 100 * (1 - mae / pmae)})
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    num = df.select_dtypes("number").columns.drop("n_test")
    for label, sub in (("Average (all 8)", df), ("Average (excl. Pune)", df[df["City"] != "Pune"])):
        avg = {c: sub[c].mean() for c in num}
        df = pd.concat([df, pd.DataFrame([{"City": label, **avg}])], ignore_index=True)
    return df


def qaoa_table(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    src = d[["coal_mw", "hydro_mw", "wind_mw", "solar_mw", "import_mw"]].sum(axis=1).replace(0, np.nan)
    t = pd.DataFrame({
        "City": d["city"], "Target_MW": d["target_demand_mw"], "Score": d["optimization_score"],
        "Matched_exact": d["matched_classical_optimum"], "Gap": d["objective_gap"],
        "Renewable_%": d["renewable_share_pct"], "Import_%": 100 * d["import_mw"] / src,
        "Cost_reduction_%": d["cost_reduction_pct"], "CO2_reduction_%": d["co2_reduction_pct"],
        "Mismatch_MW": d["mismatch_mw"], "Battery_conflict": d["battery_conflict"],
    })
    if (t["Cost_reduction_%"] < 0).any():
        warnings.append("Negative cost reduction in: " + ", ".join(t.loc[t["Cost_reduction_%"] < 0, "City"]) +
                        " (dispatch costlier than the all-coal baseline: check the demand scale)")
    heavy = t.loc[t["Import_%"] > 90, "City"].tolist()
    if heavy:
        warnings.append(f"{len(heavy)} city(ies) dispatch >90% grid import ({', '.join(heavy)}): an artefact of "
                        "coarse on/off source blocks plus unlimited import. State this in the limitations.")
    if t["Battery_conflict"].any():
        warnings.append("Battery charge and discharge both non-zero in: " + ", ".join(t.loc[t["Battery_conflict"], "City"]))
    num = t.select_dtypes("number").columns
    avg = {c: t[c].mean() for c in num}
    avg.update({"City": "Average", "Matched_exact": f"{int(t['Matched_exact'].sum())}/{len(t)}"})
    return pd.concat([t, pd.DataFrame([avg])], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="ml-training/results_v2")
    ap.add_argument("--qaoa-csv", default="optimization_results_all_cities.csv")
    a = ap.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)

    ft = forecast_table(Path(a.results_dir))
    if not ft.empty:
        ft.to_csv("paper_table_forecast.csv", index=False)
        print("=== Table 1: held-out forecasting accuracy (served model vs persistence) ===")
        print(ft.round(2).to_string(index=False))
    q = Path(a.qaoa_csv)
    if q.exists():
        qt = qaoa_table(q)
        qt.to_csv("paper_table_qaoa.csv", index=False)
        print("\n=== Table 2: QAOA dispatch results ===")
        print(qt.round(2).to_string(index=False))
    else:
        print(f"\n[skip] {q} not found: run run_all_cities_api.py first")
    if warnings:
        print("\n=== Validity warnings (read these before using the tables) ===")
        for w in warnings:
            print(" -", w)
    print("\nNote: Mumbai and Pune come from one state series, so they are not independent test cases.")


if __name__ == "__main__":
    main()