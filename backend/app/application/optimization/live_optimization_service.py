"""
Live optimization for the dashboard: QAOA dispatch of the CURRENT next-day forecast, computed in memory.

Why not read optimization_history: those rows are whatever somebody last ran, possibly against months-old
demand. The dashboard must show the optimization of today's forecast, so it asks this service instead.

How it works
  * request(city, demand_mw, as_of_date, model_version) is cheap and never blocks: it returns the cached
    result when one exists for exactly that forecast, otherwise queues a computation on ONE background
    worker (QAOA is CPU-bound; running cities one at a time keeps the API responsive) and returns an entry
    whose status is "running". The dashboard refreshes every few minutes and picks the result up when ready.
  * The cache key is (as-of day, model version, demand). A new day of data, a retrained model or a changed
    forecast therefore triggers a fresh optimization automatically; an unchanged forecast never re-runs.
  * A failed run is retried only after `retry_after_s`, so a broken city can't spin the CPU every refresh.
  * Nothing is written to the database. User-triggered runs on the QAOA tab still go to optimization_history.

State lives in this process: it is empty after a restart and is rebuilt on the first dashboard load.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from app.quantum.grid_metrics import (
    compute_co2_reduction_pct,
    compute_cost_reduction_pct,
    compute_grid_stability_score,
    compute_power_loss_reduction_pct,
)
from app.quantum.hamiltonian_builder import DispatchProblem
from app.quantum.interfaces import GridOptimizer
from app.quantum.population_data import apportioned_city_capacity
from app.quantum.operational_constraints import (
    battery_available_mw,
    battery_charge_available_mw,
    import_limit_mw,
    operational_capacity,
)


@dataclass
class LiveOptimization:
    city: str
    as_of_date: str
    model_version: str
    demand_mw: float
    status: str = "running"            # "running" | "ready" | "failed"
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None
    allocation: dict = field(default_factory=dict)
    optimization_score: float | None = None
    objective_gap: float | None = None
    matched_classical_optimum: bool | None = None
    cost_reduction_pct: float | None = None
    power_loss_reduction_pct: float | None = None
    grid_stability_score: float | None = None
    co2_reduction_pct: float | None = None
    execution_time_ms: int | None = None
    n_qubits: int | None = None

    @property
    def key(self) -> tuple:
        return (self.as_of_date, self.model_version, round(self.demand_mw, 2))


class LiveOptimizationService:
    def __init__(self, optimizer: GridOptimizer, battery_power_rating_mw: float = 100.0, retry_after_s: float = 300.0):
        self._optimizer = optimizer
        self._battery = battery_power_rating_mw
        self._retry_after_s = retry_after_s
        self._entries: dict[str, LiveOptimization] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-qaoa")

    def request(self, city: str, demand_mw: float, as_of_date: str, model_version: str) -> LiveOptimization:
        entry = LiveOptimization(city, as_of_date, model_version, float(demand_mw))
        with self._lock:
            cur = self._entries.get(city)
            if cur is not None and cur.key == entry.key:
                recently_failed = cur.status == "failed" and (time.time() - (cur.finished_at or 0)) < self._retry_after_s
                if cur.status != "failed" or recently_failed:
                    return cur
            self._entries[city] = entry
            self._pool.submit(self._run, entry)
            return entry

    def peek(self, city: str) -> LiveOptimization | None:
        return self._entries.get(city)

    def _run(self, entry: LiveOptimization) -> None:
        t0 = time.time()
        try:
            problem = DispatchProblem(
                capacity=operational_capacity(
                    entry.city,
                    apportioned_city_capacity(entry.city),
                )[0],
                target_demand_mw=entry.demand_mw,
                battery_power_rating_mw=self._battery,
                import_capacity_mw=import_limit_mw(entry.demand_mw),
                battery_available_mw=battery_available_mw(self._battery),
                battery_charge_available_mw=battery_charge_available_mw(self._battery),
            )
            raw = self._optimizer.optimize(problem)
            decoded = raw.get("recommended_decoded", raw["qaoa"]["decoded"])
            entry.allocation = decoded
            entry.optimization_score = float(raw["optimization_score"])
            entry.objective_gap = float(raw["objective_gap"])
            entry.matched_classical_optimum = bool(raw["qaoa_matches_classical_optimum"])
            entry.n_qubits = raw["qaoa"].get("n_qubits")
            entry.cost_reduction_pct = compute_cost_reduction_pct(decoded)
            entry.power_loss_reduction_pct = compute_power_loss_reduction_pct(decoded)
            entry.grid_stability_score = compute_grid_stability_score(decoded)
            entry.co2_reduction_pct = compute_co2_reduction_pct(decoded)
            entry.execution_time_ms = int((time.time() - t0) * 1000)
            entry.finished_at = time.time()
            entry.status = "ready"      # set LAST: a reader never sees a half-filled "ready" entry
        except Exception as e:  # noqa: BLE001 - background worker: record the failure, never raise
            entry.error = f"{type(e).__name__}: {e}"
            entry.finished_at = time.time()
            entry.status = "failed"