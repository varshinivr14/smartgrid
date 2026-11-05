"""
Downloads Grid-India (NLDC/POSOCO) Daily PSP report Excel files for a range of
months, so you can extend your demand dataset to the PRESENT.

This is the same official source your training data originally came from
(you used a Kaggle copy). No API key is needed.

HOW IT WORKS: Grid-India's report page (report.grid-india.in/psp_report.php)
is backed by a JSON endpoint that lists files for a financial year + month;
the files themselves are served from webcdn.grid-india.in. This is an
UNDOCUMENTED endpoint (found via an open-source community project), so it can
change without notice. Be polite (1 s between downloads) and check Grid-India's
terms of use for your intended use.

Usage (from backend/ or anywhere):
    python fetch_grid_india_psp.py                       # 2024-09 .. current month
    python fetch_grid_india_psp.py --start 2025-01 --end 2025-03
    python fetch_grid_india_psp.py --out ../ml-training/data/raw/psp_xls

If you get an SSL certificate error (the Grid-India site has had certificate
problems), re-run with --insecure. That disables certificate checking, so only
use it for this public-data download.

Output: <out>/<FY>/<YYYY-MM>/<DD.MM.YY>_NLDC_PSP.xls (+ a summary of any gaps).
Next step after downloading: parse the state-wise table (Energy Met, MU) —
send me one downloaded .xls and I will write the parser against the real layout.
"""
from __future__ import annotations

import argparse
import calendar
import json
import re
import ssl
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path

API_URL = "https://webapi.grid-india.in/api/v1/file"
CDN_BASE = "https://webcdn.grid-india.in/"
HEADERS = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}


def financial_year(year: int, month: int) -> str:
    """April-March FY, e.g. (2025, 10) -> '2025-26'; (2026, 2) -> '2025-26'."""
    start = year if month >= 4 else year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def api_list(fy: str, month2: str, ctx) -> list[dict]:
    payload = {"_source": "GRDW", "_type": "DAILY_PSP_REPORT", "_fileDate": fy, "_month": month2}
    req = urllib.request.Request(API_URL, data=json.dumps(payload).encode(), headers=HEADERS, method="POST")
    with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
        return json.loads(resp.read().decode()).get("retData", [])


def month_records(year: int, month: int, ctx, lister=api_list) -> list[dict]:
    """All Excel records for a calendar month. The report for the LAST day of a
    month is listed under the NEXT month on the portal, so both are queried."""
    mm, yy = f"{month:02d}", str(year)[-2:]
    own = [r for r in lister(financial_year(year, month), mm, ctx)
           if re.match(rf"^\d{{2}}\.{mm}\.{yy}", r.get("Title_", ""))]
    ndays = calendar.monthrange(year, month)[1]
    nxt = date(year, month, ndays) + timedelta(days=1)
    last_prefix = f"{ndays:02d}.{mm}.{yy}"
    spill = [r for r in lister(financial_year(nxt.year, nxt.month), f"{nxt.month:02d}", ctx)
             if r.get("Title_", "").startswith(last_prefix)]
    seen, out = set(), []
    for r in own + spill:
        path = r.get("FilePath", "")
        if path.lower().endswith((".xls", ".xlsx")) and path not in seen:
            seen.add(path)
            out.append(r)
    return out


def download(url: str, dest: Path, ctx) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120, context=ctx) as resp:
        dest.write_bytes(resp.read())


def parse_ym(s: str) -> tuple[int, int]:
    y, m = s.split("-")
    return int(y), int(m)


def months_between(start: tuple[int, int], end: tuple[int, int]):
    y, m = start
    while (y, m) <= end:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def main() -> None:
    today = date.today()
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-09", help="YYYY-MM (default 2024-09, to overlap your training data)")
    ap.add_argument("--end", default=f"{today.year}-{today.month:02d}", help="YYYY-MM (default: current month)")
    ap.add_argument("--out", default="psp_xls")
    ap.add_argument("--insecure", action="store_true", help="skip SSL certificate verification")
    args = ap.parse_args()

    ctx = ssl.create_default_context()
    if args.insecure:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

    out_root = Path(args.out)
    got_dates: set[date] = set()
    totals = {"downloaded": 0, "skipped": 0, "failed": 0}

    for y, m in months_between(parse_ym(args.start), parse_ym(args.end)):
        folder = out_root / financial_year(y, m) / f"{y}-{m:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {y}-{m:02d} ===", flush=True)
        try:
            records = month_records(y, m, ctx)
        except Exception as e:  # noqa: BLE001
            print(f"  [ERROR] listing failed: {e}")
            totals["failed"] += 1
            continue
        print(f"  {len(records)} Excel report(s) listed")
        for r in records:
            title = re.sub(r'[\\/*?:"<>|]', "_", r.get("Title_", "report")).strip()
            ext = ".xlsx" if r["FilePath"].lower().endswith(".xlsx") else ".xls"
            dest = folder / (re.sub(r"\.(xlsx|xls)$", "", title, flags=re.I) + ext)
            mt = re.match(r"^(\d{2})\.(\d{2})\.(\d{2})", title)
            if mt:
                d, mo, yy = map(int, mt.groups())
                got_dates.add(date(2000 + yy, mo, d))
            if dest.exists():
                totals["skipped"] += 1
                continue
            try:
                download(CDN_BASE + r["FilePath"], dest, ctx)
                totals["downloaded"] += 1
                print(f"  [DOWN] {dest.name}", flush=True)
                time.sleep(1)
            except Exception as e:  # noqa: BLE001
                totals["failed"] += 1
                print(f"  [FAIL] {dest.name}: {e}")

    start_d = date(*parse_ym(args.start), 1)
    end_d = min(today - timedelta(days=1), date(*parse_ym(args.end), calendar.monthrange(*parse_ym(args.end))[1]))
    missing = [start_d + timedelta(days=i) for i in range((end_d - start_d).days + 1)
               if start_d + timedelta(days=i) not in got_dates]
    print(f"\nDownloaded {totals['downloaded']}, already present {totals['skipped']}, failed {totals['failed']}")
    print(f"Report dates found: {len(got_dates)}; missing in range: {len(missing)}")
    if missing:
        print("  e.g. missing:", ", ".join(d.isoformat() for d in missing[:10]), "..." if len(missing) > 10 else "")
        print("  (the most recent day or two are normally not published yet)")


if __name__ == "__main__":
    main()