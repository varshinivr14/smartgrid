"""
Parses the state-wise table ("C. Power Supply Position in States") from every
downloaded Grid-India daily PSP file into ONE long CSV.

Usage:
    pip install xlrd==1.2.0 pandas        # xlrd 1.2.0 is needed for .xls files
    python parse_psp_states.py                          # reads ./psp_xls
    python parse_psp_states.py --src psp_xls --out psp_state_daily.csv

Output columns: date, state, energy_met_mu, max_demand_met_mw, energy_shortage_mu
  - date = the DATA date, taken from the filename (e.g. 02.05.26 -> 2026-05-02).
    Each report is stamped with the NEXT day as its "Date of Reporting"; the
    parser checks this for every file and lists any file where it differs.
  - energy_met_mu is the same quantity your training data used (MU/day).
Columns are located by their header text, not fixed positions, and the table
is read until the first blank state cell, so small layout shifts won't break it.
Nothing is imputed: unparseable cells become empty.
"""
from __future__ import annotations

import argparse
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd


def to_num(v):
    if v is None:
        return None
    try:
        return float(str(v).replace(",", "").strip())
    except ValueError:
        return None


def load_sheet_rows(path: Path) -> list[list]:
    """Rows of the 'MOP_E' sheet as lists of cell values."""
    if path.suffix.lower() == ".xls":
        import xlrd  # needs xlrd==1.2.0
        wb = xlrd.open_workbook(str(path))
        name = next((n for n in wb.sheet_names() if "mop" in n.lower()), None)
        if name is None:
            raise ValueError(f"no MOP sheet; sheets={wb.sheet_names()}")
        s = wb.sheet_by_name(name)
        return [[s.cell_value(r, c) for c in range(s.ncols)] for r in range(s.nrows)]
    from openpyxl import load_workbook
    wb = load_workbook(str(path), read_only=True, data_only=True)
    name = next((n for n in wb.sheetnames if "mop" in n.lower()), None)
    if name is None:
        raise ValueError(f"no MOP sheet; sheets={wb.sheetnames}")
    rows = [list(r) for r in wb[name].iter_rows(values_only=True)]
    wb.close()
    return rows


def txt(v) -> str:
    return " ".join(str(v).split()) if v not in (None, "") else ""


def data_date_from_name(name: str) -> date:
    m = re.search(r"(\d{2})[._](\d{2})[._](\d{2})", name)
    if not m:
        raise ValueError("cannot read DD.MM.YY from filename")
    d, mo, y = map(int, m.groups())
    return date(2000 + y, mo, d)


def reporting_date(rows) -> date | None:
    for r in rows[:8]:
        for i, c in enumerate(r):
            if "date of reporting" in txt(c).lower():
                for later in r[i + 1:]:
                    s = txt(later)
                    if s:
                        for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%d/%m/%Y"):
                            try:
                                return datetime.strptime(s, fmt).date()
                            except ValueError:
                                pass
                        return None
    return None


def parse_file(path: Path) -> tuple[list[dict], date | None]:
    rows = load_sheet_rows(path)
    hdr = next((i for i, r in enumerate(rows) if len(r) > 1 and txt(r[1]).lower() == "states"), None)
    if hdr is None:
        raise ValueError("state table header ('States') not found")
    ncol = max(len(r) for r in rows[hdr - 1: hdr + 1])
    col_text = {c: (txt(rows[hdr - 1][c] if c < len(rows[hdr - 1]) else "") + " " +
                    txt(rows[hdr][c] if c < len(rows[hdr]) else "")).lower() for c in range(ncol)}
    col_energy = next((c for c, t in col_text.items() if "energy met" in t), None)
    col_maxdem = next((c for c, t in col_text.items() if "during the day" in t), None)
    col_short = next((c for c, t in col_text.items() if "energy" in t and "shortage" in t and "met" not in t), None)
    if col_energy is None:
        raise ValueError("'Energy Met' column not found in header")

    day = data_date_from_name(path.name)
    out = []
    for r in rows[hdr + 1:]:
        state = txt(r[1]) if len(r) > 1 else ""
        if not state:
            break
        out.append({
            "date": day.isoformat(),
            "state": state,
            "energy_met_mu": to_num(r[col_energy]),
            "max_demand_met_mw": to_num(r[col_maxdem]) if col_maxdem is not None else None,
            "energy_shortage_mu": to_num(r[col_short]) if col_short is not None else None,
        })
    if not out:
        raise ValueError("state table had no rows")
    return out, reporting_date(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="psp_xls")
    ap.add_argument("--out", default="psp_state_daily.csv")
    args = ap.parse_args()

    files = sorted(p for p in Path(args.src).rglob("*") if p.suffix.lower() in (".xls", ".xlsx") and not p.name.startswith("~"))
    if not files:
        raise SystemExit(f"No .xls/.xlsx files found under {args.src}")

    records, errors, date_flags = [], [], []
    for p in files:
        try:
            recs, rep = parse_file(p)
            records.extend(recs)
            day = date.fromisoformat(recs[0]["date"])
            if rep is not None and rep != day + timedelta(days=1):
                date_flags.append((p.name, day.isoformat(), rep.isoformat()))
        except Exception as e:  # noqa: BLE001
            errors.append((p.name, str(e)))

    if not records:
        raise SystemExit("Nothing parsed. First errors: " + "; ".join(f"{n}: {m}" for n, m in errors[:3]))

    df = pd.DataFrame(records).drop_duplicates(["date", "state"], keep="last").sort_values(["date", "state"])
    df.to_csv(args.out, index=False)

    days = sorted(df["date"].unique())
    all_days = pd.date_range(days[0], days[-1]).strftime("%Y-%m-%d")
    missing = sorted(set(all_days) - set(days))
    print(f"Parsed {len(files) - len(errors)}/{len(files)} files -> {args.out}")
    print(f"Date range {days[0]} .. {days[-1]} | {len(days)} days | {df['state'].nunique()} distinct state names")
    print(f"Missing days inside the range: {len(missing)}" + (f"  e.g. {missing[:8]}" if missing else ""))
    if date_flags:
        print(f"WARNING: {len(date_flags)} file(s) whose 'Date of Reporting' is not filename-date + 1 (check these):")
        for f in date_flags[:8]:
            print("  ", f)
    for n, m in errors[:10]:
        print(f"[ERROR] {n}: {m}")
    needed = ["Delhi", "Maharashtra", "Karnataka", "Telangana", "Tamil Nadu", "West Bengal", "Gujarat"]
    absent = [s for s in needed if s not in set(df["state"])]
    print("States for your 8 cities:", "all present" if not absent else f"MISSING {absent}")


if __name__ == "__main__":
    main()