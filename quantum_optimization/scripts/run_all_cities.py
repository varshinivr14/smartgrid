"""
Runs the REAL QAOA optimization for every city through your running backend
API and writes one results CSV. Every number comes from your actual backend
(real LSTM forecast -> real QUBO/QAOA -> real grid_metrics formulas); nothing
is recomputed here.

Usage (backend must be running on :8000):
    cd backend
    python run_all_cities_api.py                 # prompts for password
    python run_all_cities_api.py admin           # username as argument

Output: backend/optimization_results_all_cities.csv
Only the Python standard library is used.
"""
from __future__ import annotations

import csv
import getpass
import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000/api/v1"
POLL_SECONDS = 3
MAX_WAIT_SECONDS = 900  # per city


def call(method: str, path: str, token: str | None = None, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{BASE}{path}", data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path} -> HTTP {e.code}: {e.read().decode()[:300]}") from e


def run_city(token: str, city: dict) -> dict:
    latest = call("GET", f"/forecast/{city['name']}/latest-available-date", token)
    as_of = latest["latest_available_date"]
    accepted = call(
        "POST",
        f"/optimization/{city['id']}/run",
        token,
        {"forecast_as_of_date": as_of, "battery_power_rating_mw": 100},
    )
    job_id = accepted["job_id"]
    waited = 0
    while waited < MAX_WAIT_SECONDS:
        time.sleep(POLL_SECONDS)
        waited += POLL_SECONDS
        job = call("GET", f"/optimization/jobs/{job_id}", token)
        if job["status"] == "completed":
            return job["result"]
        if job["status"] == "failed":
            raise RuntimeError(f"job failed: {job.get('error')}")
    raise RuntimeError(f"timed out after {MAX_WAIT_SECONDS}s")


def main() -> None:
    username = sys.argv[1] if len(sys.argv) > 1 else input("Username: ")
    password = getpass.getpass("Password: ")
    token = call("POST", "/auth/login", None, {"username": username, "password": password})["access_token"]

    cities = call("GET", "/cities", token)
    rows, failures = [], []

    for city in cities:
        print(f"\n=== {city['name']} (id {city['id']}) ===", flush=True)
        started = time.time()
        try:
            r = run_city(token, city)
        except Exception as e:  # one city failing must not abort the rest
            print(f"  [FAILED] {e}")
            failures.append((city["name"], str(e)))
            continue
        a = r["allocation_result"]
        renewable = a["hydro_mw"] + a["wind_mw"] + a["solar_mw"]
        rows.append({
            "city": city["name"],
            "target_demand_mw": a["target_demand_mw"],
            "optimization_score": r["optimization_score"],
            "matched_classical_optimum": r["matched_classical_optimum"],
            "objective_gap": r["objective_gap"],
            "coal_mw": a["coal_mw"], "hydro_mw": a["hydro_mw"], "wind_mw": a["wind_mw"],
            "solar_mw": a["solar_mw"], "import_mw": a["import_mw"],
            "battery_charge_mw": a["battery_charge_mw"],
            "battery_discharge_mw": a["battery_discharge_mw"],
            "mismatch_mw": a["mismatch_mw"], "battery_conflict": a["battery_conflict"],
            "renewable_share_pct": round(100 * renewable / max(a["total_supply_mw"], 1), 2),
            "cost_reduction_pct": r["cost_reduction_pct"],
            "power_loss_reduction_pct": r["power_loss_reduction_pct"],
            "grid_stability_score": r["grid_stability_score"],
            "execution_time_ms": r["execution_time_ms"],
        })
        print(f"  score={r['optimization_score']} matched={r['matched_classical_optimum']} "
              f"cost_reduction={r['cost_reduction_pct']}% ({time.time() - started:.0f}s)")

    # CO2 reduction is not stored per run; the dashboard computes it with the
    # real compute_co2_reduction_pct from each city's latest allocation.
    overview = call("GET", "/dashboard/overview", token)
    co2 = {c["city_name"]: c["co2_reduction_pct"] for c in overview["cities"]}
    for row in rows:
        row["co2_reduction_pct"] = co2.get(row["city"])

    if rows:
        out = "optimization_results_all_cities.csv"
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        n = len(rows)
        avg = lambda k: sum(r[k] for r in rows if r[k] is not None) / n
        print(f"\nSaved {n} cities -> {out}")
        print(f"Avg optimization score : {avg('optimization_score'):.2f}")
        print(f"Avg cost reduction     : {avg('cost_reduction_pct'):.2f}%")
        print(f"Avg CO2 reduction      : {avg('co2_reduction_pct'):.2f}%")
        print(f"Matched classical optimum: {sum(r['matched_classical_optimum'] for r in rows)}/{n}")
    for name, err in failures:
        print(f"FAILED: {name}: {err}")


if __name__ == "__main__":
    main()