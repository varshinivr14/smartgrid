"""
Side-by-side TEST comparison on identical rows: persistence, same-weekday-last-week,
GBT, LSTM, and the simple average of GBT+LSTM. Run after both eval runs.
    python compare_models.py
"""
import pandas as pd

from common import CITIES, RESULTS_DIR, metrics

rows = []
for city in CITIES:
    pg, pl = (RESULTS_DIR / "preds" / f"{city.lower()}_{m}.csv" for m in ("gbt", "lstm"))
    if not (pg.exists() and pl.exists()):
        print(f"[skip] {city}: need both gbt and lstm eval predictions"); continue
    g = pd.read_csv(pg, parse_dates=["as_of"]); l = pd.read_csv(pl, parse_dates=["as_of"])
    d = g.merge(l, on="as_of", suffixes=("_g", "_l"))
    for h, y, base in ((1, "y1", "seasonal1"), (7, "y7", "persist")):
        cand = {"persistence": d[f"persist_g"], "weekday_naive": d[f"{base}_g"],
                "gbt": d[f"p{h}_g"], "lstm": d[f"p{h}_l"], "avg(gbt,lstm)": (d[f"p{h}_g"] + d[f"p{h}_l"]) / 2}
        r = {"city": city, "horizon": f"next_{'day' if h == 1 else 'week'}", "n": len(d)}
        for k, p in cand.items():
            m = metrics(d[f"{y}_g"], p)
            r[f"{k}_mae"], r[f"{k}_mape"] = round(m["mae"], 1), round(m["mape"], 2)
        scores = {k: r[f"{k}_mae"] for k in cand}
        r["best"] = min(scores, key=scores.get)
        rows.append(r)

df = pd.DataFrame(rows)
df.to_csv(RESULTS_DIR / "comparison.csv", index=False)
pd.set_option("display.width", 250)
print(df[["city", "horizon", "n"] + [f"{k}_mape" for k in ("persistence", "weekday_naive", "gbt", "lstm", "avg(gbt,lstm)")] + ["best"]]
      .rename(columns=lambda c: c.replace("_mape", " MAPE%")).to_string(index=False))