"""
Ingests daily NLDC "Power Supply Position" (PSP) reports (.xls, one file per
day, e.g. 03_06_25_NLDC_PSP.xls) and APPENDS them to the existing per-city
training/serving CSVs, using the exact same transformation chain as
build_training_dataset.py:

    state Energy Met (MU/day)
      -> x (1000/24)             -> average MW          (MU_PER_DAY_TO_AVG_MW)
      -> x population share      -> city total_demand_mw (apportion_to_city)
      -> CEA sector split        -> residential/commercial/industrial
      -> FY21-22 generation mix  -> coal/hydro/... columns (if the mix CSV exists)

Why this is a valid continuation of the old data: Section C of the PSP report
("Power Supply Position in States") publishes per-state "Energy Met (MU)" for
the PREVIOUS day, which is the same quantity as the POSOCO state-wise daily
consumption the model was trained on. The report is dated the day AFTER the
data ("Date of Reporting"), so data_date = reporting_date - 1 (this matches the
dd_mm_yy in the file name).

Existing rows are NEVER overwritten. Only dates not already present are added.
If new dates overlap old ones, the overlap is compared as a unit-consistency
check between the two sources.

Usage (from ml-training/scripts/):
    python ingest_nldc_psp.py --psp-dir ../data/raw/nldc_psp
    python ingest_nldc_psp.py --psp-dir ../data/raw/nldc_psp --dry-run
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data_preparation import (  # noqa: E402
    CITY_TO_STATE,
    MU_PER_DAY_TO_AVG_MW,
    apply_generation_mix,
    apportion_to_city,
    disaggregate_by_category,
    load_generation_mix,
)

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
STATE_STORE = RAW_DIR / "nldc_state_daily_mu.csv"   # cumulative parsed store
GENERATION_CSV = RAW_DIR / "RS_Session_267_AU_944_B_ii_a.csv"

# normalized-name -> canonical name used by CITY_TO_STATE / the old dataset
_STATE_KEYS = {
    "delhi": "Delhi", "maharashtra": "Maharashtra", "maharastra": "Maharashtra",
    "karnataka": "Karnataka", "telangana": "Telangana", "tamilnadu": "Tamil Nadu",
    "westbengal": "West Bengal", "gujarat": "Gujarat",
}


def _norm(x) -> str:
    return re.sub(r"[^a-z]", "", str(x).lower())


# ---------------------------------------------------------------------------
# Parsing one report
# ---------------------------------------------------------------------------

def parse_psp_file(path: Path) -> tuple[pd.Timestamp, dict[str, float]]:
    """Returns (data_date, {state: energy_met_MU}) for the 7 target states."""
    raw = pd.read_excel(path, sheet_name="MOP_E", header=None, engine="xlrd")

    # 1. Reporting date (top of sheet) -> data date is the day before.
    report_date = None
    for r in range(min(10, len(raw))):
        for v in raw.iloc[r]:
            if isinstance(v, (datetime, pd.Timestamp)):
                report_date = pd.Timestamp(v)
            elif isinstance(v, str) and re.fullmatch(r"\d{1,2}-[A-Za-z]{3}-\d{4}", v.strip()):
                report_date = pd.to_datetime(v.strip(), format="%d-%b-%Y")
    if report_date is None:
        raise ValueError("could not find 'Date of Reporting' in the first rows of MOP_E")
    data_date = (report_date - pd.Timedelta(days=1)).normalize()

    # 2. Locate Section C and its 'Energy Met' column (don't hardcode positions:
    #    layouts shift slightly between report vintages).
    sec_c = next((i for i in range(len(raw))
                  if "powersupplypositioninstates" in _norm(raw.iloc[i, 0])), None)
    if sec_c is None:
        raise ValueError("Section C 'Power Supply Position in States' not found")

    energy_col = header_row = None
    for i in range(sec_c + 1, min(sec_c + 6, len(raw))):
        for j, v in enumerate(raw.iloc[i]):
            if _norm(v).startswith("energymet"):
                energy_col, header_row = j, i
                break
        if energy_col is not None:
            break
    if energy_col is None:
        raise ValueError("'Energy Met' column not found under Section C")

    # 3. Read state rows until the next section ('D. Transnational ...').
    out: dict[str, float] = {}
    for i in range(header_row + 1, len(raw)):
        row = raw.iloc[i]
        if re.match(r"^\s*d\.", str(row.iloc[0]).lower()):
            break
        for j in range(0, min(3, len(row))):
            key = _STATE_KEYS.get(_norm(row.iloc[j]))
            if key:
                val = pd.to_numeric(row.iloc[energy_col], errors="coerce")
                if pd.notna(val):
                    out[key] = float(val)
                break

    wanted = set(CITY_TO_STATE.values())
    missing = wanted - set(out)
    if missing:
        raise ValueError(f"states missing from report: {sorted(missing)}")

    # 4. Cross-check against dd_mm_yy in the filename, when present.
    m = re.match(r"(\d{2})_(\d{2})_(\d{2})", path.name)
    if m:
        fname_date = pd.Timestamp(year=2000 + int(m[3]), month=int(m[2]), day=int(m[1]))
        if fname_date != data_date:
            print(f"  [warn] {path.name}: filename date {fname_date.date()} != "
                  f"report date-1 {data_date.date()} — using the report's date")
    return data_date, out


def parse_folder(psp_dir: Path) -> pd.DataFrame:
    rows, failures = {}, []
    for f in sorted(list(psp_dir.glob("*.xls")) + list(psp_dir.glob("*.xlsx"))):
        try:
            d, vals = parse_psp_file(f)
            rows[d] = vals
        except Exception as e:  # noqa: BLE001 — one bad file shouldn't stop the batch
            failures.append((f.name, str(e)))
    df = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    df.index.name = "Dates"
    for name, err in failures:
        print(f"  [FAILED] {name}: {err}")
    print(f"Parsed {len(df)} daily reports ({len(failures)} failed).")
    return df


# ---------------------------------------------------------------------------
# Append to the per-city CSVs
# ---------------------------------------------------------------------------

def build_city_rows(state_mu: pd.DataFrame, city: str, gen_shares) -> pd.DataFrame:
    state = CITY_TO_STATE[city]
    state_mw = state_mu[state] * MU_PER_DAY_TO_AVG_MW
    total = apportion_to_city(state_mw, city)
    parts = [total.rename("total_demand_mw"), disaggregate_by_category(total)]
    if gen_shares is not None:
        parts.append(apply_generation_mix(total, gen_shares.loc[state]))
    out = pd.concat(parts, axis=1)
    out.index.name = "date"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--psp-dir", type=Path, help="Folder of daily *_NLDC_PSP.xls files (parses them itself)")
    g.add_argument("--psp-csv", type=Path, help="Long CSV from parse_psp_states.py (date,state,energy_met_mu,...)")
    ap.add_argument("--dry-run", action="store_true", help="Parse + report, write nothing")
    args = ap.parse_args()

    if args.psp_csv:
        long = pd.read_csv(args.psp_csv, parse_dates=["date"])
        long["state"] = long["state"].map(lambda x: _STATE_KEYS.get(_norm(x)))
        long = long.dropna(subset=["state"])
        parsed = long.pivot_table(index="date", columns="state", values="energy_met_mu", aggfunc="last").sort_index()
        parsed.index.name = "Dates"
        parsed = parsed[sorted(set(CITY_TO_STATE.values()))]
        print(f"Loaded {len(parsed)} days from {args.psp_csv}")
    else:
        parsed = parse_folder(args.psp_dir)
    if parsed.empty:
        sys.exit("Nothing parsed — aborting.")
    nonpos = int((parsed <= 0).sum().sum())
    if nonpos:
        print(f"[warn] {nonpos} non-positive state value(s) in the PSP data ignored (treated as missing).")
        parsed = parsed.where(parsed > 0)

    # Merge into the cumulative state store (new parse wins for the same date).
    if STATE_STORE.exists():
        old_store = pd.read_csv(STATE_STORE, index_col="Dates", parse_dates=True)
        parsed = pd.concat([old_store[~old_store.index.isin(parsed.index)], parsed]).sort_index()
    if not args.dry_run:
        parsed.to_csv(STATE_STORE)
        print(f"State store -> {STATE_STORE} ({len(parsed)} days, "
              f"{parsed.index.min().date()} .. {parsed.index.max().date()})")

    gen_shares = load_generation_mix(str(GENERATION_CSV)) if GENERATION_CSV.exists() else None
    if gen_shares is None:
        print("[note] generation-mix CSV not found: coal/hydro/... columns will be NaN on new rows "
              "(they are not model features).")

    for city in CITY_TO_STATE:
        path = PROCESSED_DIR / f"{city.lower()}.csv"
        new_all = build_city_rows(parsed, city, gen_shares)
        if not path.exists():
            print(f"{city:10s}: no existing {path.name}; skipping"); continue
        old = pd.read_csv(path, index_col="date", parse_dates=True)

        # Unit-consistency check on any overlapping dates (old source vs NLDC).
        overlap = old.index.intersection(new_all.index)
        if len(overlap):
            diff = (new_all.loc[overlap, "total_demand_mw"] / old.loc[overlap, "total_demand_mw"] - 1).abs()
            print(f"{city:10s}: {len(overlap)} overlapping days, median |diff| = {100*diff.median():.2f}% "
                  f"(should be ~0-2%; a large value means the two sources differ in definition)")

        new_rows = new_all.loc[~new_all.index.isin(old.index)].reindex(columns=old.columns)
        new_rows = new_rows.dropna(subset=["total_demand_mw"])   # never append a bad/empty day; a later run can add it
        if new_rows.empty:
            print(f"{city:10s}: nothing new"); continue

        gap_days = (new_rows.index.min() - old.index.max()).days - 1
        merged = pd.concat([old, new_rows]).sort_index()
        # trailing contiguous run (what the LSTM can actually use)
        full = pd.date_range(merged.index.min(), merged.index.max(), freq="D")
        miss = full.difference(merged.index)
        run_start = (miss.max() + pd.Timedelta(days=1)) if len(miss) else merged.index.min()
        run_len = (merged.index.max() - run_start).days + 1
        print(f"{city:10s}: +{len(new_rows)} rows ({new_rows.index.min().date()}..{new_rows.index.max().date()}); "
              f"gap vs old data = {max(gap_days,0)} days; contiguous run at the end = {run_len} days")

        if not args.dry_run:
            shutil.copy(path, path.with_suffix(".csv.bak"))
            merged.to_csv(path)


if __name__ == "__main__":
    main()