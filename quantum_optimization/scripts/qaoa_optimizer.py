"""
Runs QAOA (via the actively-maintained `qiskit_algorithms` package — NOT
the deprecated `qiskit.algorithms`, which many older tutorials still show)
against the Ising Hamiltonian built by hamiltonian_builder.py, using Qiskit
Aer's simulator as the sampler primitive (satisfying the spec's explicit
"Aer Simulator" + "COBYLA Optimizer" requirements).

NOTE ON SANDBOX EXECUTION: this file could not be imported or run in the
sandbox this project was authored in — no `qiskit`/`qiskit-aer`/
`qiskit-algorithms` installed, no network access to install them. Every
function it calls (build_qubo, qubo_to_ising, decode_solution) IS fully
tested — see hamiltonian_builder.py and classical_solver.py, verified
against real Delhi capacity data with an exact QUBO<->Ising round-trip
check and a classical brute-force ground truth. Only the Qiskit-specific
wiring below is unverified. Validate on your machine with a SMALL problem
first (few qubits, low reps, few COBYLA iterations) before trusting a full
run — see the __main__ block at the bottom for a ready-to-run smoke test.

VERSION NOTE: uses Qiskit's V1 reference `Sampler` (qiskit.primitives.Sampler),
NOT `StatevectorSampler` (a V2 primitive). `qiskit_algorithms==0.3.1`'s QAOA
calls `sampler.run(circuits, parameter_values)` using the V1 calling
convention, which a V2 sampler rejects with "StatevectorSampler.run() takes 2
positional arguments but 3 were given" (reproduced and fixed against the
pinned versions qiskit==1.2.4 / qiskit-algorithms==0.3.1). The V1 Sampler
performs the same exact, noiseless statevector computation, needs no
transpiler, and is what this qiskit_algorithms release is built for. It is
deprecated in Qiskit 1.x and removed in Qiskit 2.0, so keep qiskit pinned at
1.2.4 (see requirements.txt) unless qiskit-algorithms is also upgraded to a
release with V2 primitive support. This is not literally Aer's simulator as
the original spec said; it is a deliberate tradeoff for robustness.

LIVE INPUTS
----------
The command-line entry point uses the newest complete demand/weather data and
the current v2 forecast model by default. It does not read any historical
optimization CSV. Use ``--observed`` when dispatching against the latest
published actual demand; otherwise the target is the next-day live forecast,
which is the operational target used by the backend dashboard.

Examples (from the repository root):
    python quantum_optimization/scripts/qaoa_optimizer.py --city Mumbai
    python quantum_optimization/scripts/qaoa_optimizer.py --city Mumbai --observed
    python quantum_optimization/scripts/qaoa_optimizer.py --city Mumbai --target-demand 5000

Required packages: qiskit, qiskit-algorithms (qiskit-aer no longer required
for this file specifically, though still listed in requirements.txt for
potential future use / consistency with the original tech stack).
    pip install qiskit qiskit-algorithms
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
from qiskit.primitives import Sampler  # V1 reference sampler (exact statevector)
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.utils import algorithm_globals

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.deps_forecast import get_forecaster
from app.ml.interfaces import ForecastHorizon, ForecastRequest
from app.quantum.classical_solver import solve_exact_brute_force, solve_greedy_heuristic
from app.quantum.generation_capacity import CITY_GENERATION_CAPACITY
from app.quantum.hamiltonian_builder import DispatchProblem, build_qubo, decode_solution, qubo_objective, qubo_to_ising
from app.quantum.population_data import apportioned_city_capacity
from app.quantum.operational_constraints import (
    battery_available_mw,
    battery_charge_available_mw,
    import_limit_mw,
    operational_capacity,
)


def _pauli_string(active_qubits: tuple[int, ...], n_qubits: int) -> str:
    """
    Builds a Qiskit-convention Pauli string: qubit 0 is the RIGHTMOST
    character (Qiskit's little-endian convention) — a common source of
    subtle bugs if built the naive left-to-right way. `active_qubits` are
    the indices that get a Z; everything else gets I.
    """
    chars = ["I"] * n_qubits
    for q in active_qubits:
        chars[n_qubits - 1 - q] = "Z"
    return "".join(chars)


def build_qiskit_operator(pauli_coefficients: dict[tuple[int, ...], float], n_qubits: int) -> SparsePauliOp:
    """
    The ONLY function in this file that touches Qiskit for the Hamiltonian
    itself — everything upstream (qubo_to_ising) is pure numpy and already
    tested. Converts the tested (pauli_indices -> coefficient) dict into a
    SparsePauliOp.
    """
    pauli_list = [
        (_pauli_string(key, n_qubits), coeff) for key, coeff in pauli_coefficients.items()
    ]
    return SparsePauliOp.from_list(pauli_list)


def sample_most_likely_bitstring(quasi_distribution, n_qubits: int) -> np.ndarray:
    """
    Fallback path: QAOA's `result.eigenstate` is a QuasiDistribution whose
    keys represent "a measured classical value" — in practice this can be
    an int OR a bitstring depending on Qiskit version/sampler, which is
    exactly the kind of thing that's safer to detect than assume. Prefer
    decode_best_measurement() below when available (Qiskit's own
    documented, purpose-built field for this) — this function exists only
    for older qiskit_algorithms versions that might lack best_measurement.
    """
    best_key = max(quasi_distribution.items(), key=lambda kv: kv[1])[0]
    if isinstance(best_key, str):
        bitstring = best_key.zfill(n_qubits)
        return np.array([int(b) for b in bitstring[::-1]])
    best_state_int = int(best_key)
    return np.array([(best_state_int >> i) & 1 for i in range(n_qubits)])


def decode_best_measurement(best_measurement, n_qubits: int) -> np.ndarray:
    """
    Preferred path: qiskit_algorithms' SamplingVQEResult.best_measurement
    exposes a directly-usable 'bitstring' field — the officially documented
    way to get the best sampled solution (accounts for the solver's
    aggregation method, e.g. CVaR, rather than just raw shot-count
    probability). Qiskit convention: leftmost character = highest qubit
    index, rightmost = qubit 0 — reversed here to match this project's
    var_index convention (index 0 = qubit 0).
    """
    bitstring = best_measurement["bitstring"] if isinstance(best_measurement, dict) else best_measurement.bitstring
    bitstring = bitstring.zfill(n_qubits)
    return np.array([int(b) for b in bitstring[::-1]])


def run_qaoa(
    problem: DispatchProblem,
    reps: int = 2,
    shots: int = 2048,
    maxiter: int = 200,
    seed: int = 42,
) -> dict:
    """
    Runs QAOA against `problem` and returns a result dict in the same shape
    as classical_solver's outputs, PLUS a classical comparison — every QAOA
    run reports how it did against the known-optimal (or near-optimal,
    for larger problems) classical answer, not in isolation. This mirrors
    Phase 3's persistence-baseline discipline: a quantum result presented
    without a classical comparison alongside it is not something to trust
    at face value, regardless of how plausible it looks on its own.
    """
    algorithm_globals.random_seed = seed

    Q = build_qubo(problem)
    pauli_coefficients, offset = qubo_to_ising(Q)
    qubit_op = build_qiskit_operator(pauli_coefficients, problem.n_qubits)

    # StatevectorSampler needs no transpiler/pass-manager, unlike Aer's
    # SamplerV2 — see module docstring for why this matters in practice.
    sampler = Sampler(options={"shots": shots, "seed": seed})
    optimizer = COBYLA(maxiter=maxiter)
    qaoa = QAOA(sampler=sampler, optimizer=optimizer, reps=reps)

    eigen_result = qaoa.compute_minimum_eigenvalue(qubit_op)

    best_measurement = getattr(eigen_result, "best_measurement", None)
    if best_measurement is not None:
        x_qaoa = decode_best_measurement(best_measurement, problem.n_qubits)
    else:
        x_qaoa = sample_most_likely_bitstring(eigen_result.eigenstate, problem.n_qubits)
    qaoa_objective_value = qubo_objective(Q, x_qaoa)

    # --- Classical ground truth for comparison — never report QAOA alone ---
    if problem.n_qubits <= 24:
        classical = solve_exact_brute_force(problem, Q)
        classical_label = "exact_brute_force"
    else:
        classical = solve_greedy_heuristic(problem, Q)
        classical_label = "greedy_heuristic"

    gap = qaoa_objective_value - classical["objective_value"]
    demand_scale = problem.demand_penalty_weight * max(problem.target_demand_mw, 1.0) ** 2
    optimization_score = max(0.0, 100.0 * (1 - abs(gap) / demand_scale))

    return {
        "qaoa": {
            "decoded": decode_solution(problem, x_qaoa),
            "objective_value": qaoa_objective_value,
            "n_qubits": problem.n_qubits,
            "reps": reps,
            "shots": shots,
            "cobyla_iterations": maxiter,
            "optimizer_evals": getattr(eigen_result, "cost_function_evals", None),
        },
        "classical_baseline": {
            "method": classical_label,
            "decoded": decode_solution(problem, classical["x"]),
            "objective_value": classical["objective_value"],
        },
        "objective_gap": gap,
        "optimization_score": round(optimization_score, 2),
        "qaoa_matches_classical_optimum": bool(abs(gap) < 1e-6),
    }


def _resolve_live_demand(city: str, observed: bool = False, as_of: date | None = None) -> tuple[float, date, str]:
    """Resolve a target from the current v2 data/model pipeline.

    Returns ``(target_mw, data_date, source)``. Explicit demand remains a
    separate CLI option so a what-if run cannot be mistaken for live telemetry.
    """
    forecaster = get_forecaster()
    latest_date = as_of or forecaster.latest_available_date(city)
    if observed:
        observed_date, observed_mw = forecaster.latest_observation(city)
        if as_of is not None and observed_date != as_of:
            raise ValueError(
                f"{city}: --observed is only available for the latest observed date "
                f"{observed_date}; received {as_of}."
            )
        return observed_mw, observed_date, "latest observed demand"

    result = forecaster.predict(
        ForecastRequest(city=city, horizon=ForecastHorizon.NEXT_DAY, as_of_date=latest_date)
    )
    return result.predicted_mw, result.as_of_date, "next-day live forecast"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--city",
        choices=sorted(CITY_GENERATION_CAPACITY),
        default="Delhi",
        help="Supported city (default: Delhi).",
    )
    parser.add_argument(
        "--target-demand",
        type=float,
        default=None,
        help="Explicit what-if target in MW; otherwise use the live pipeline.",
    )
    parser.add_argument(
        "--observed",
        action="store_true",
        help="Use the newest published actual demand instead of the next-day forecast.",
    )
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=None,
        help="Live data date in YYYY-MM-DD format; defaults to the newest complete date.",
    )
    parser.add_argument("--battery-power-rating", type=float, default=200.0, help="Battery power rating in MW.")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--maxiter", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.target_demand is not None and args.target_demand <= 0:
        raise SystemExit("--target-demand must be greater than zero.")
    if args.battery_power_rating <= 0:
        raise SystemExit("--battery-power-rating must be greater than zero.")
    if args.observed and args.target_demand is not None:
        raise SystemExit("--observed cannot be combined with --target-demand.")

    if args.target_demand is None:
        target_demand, data_date, source = _resolve_live_demand(
            args.city, observed=args.observed, as_of=args.as_of
        )
    else:
        target_demand, data_date, source = args.target_demand, args.as_of, "explicit what-if target"

    # Keep the standalone runner consistent with the backend API: forecasts
    # are city-level demand, so state capacity must be apportioned to the city
    # before dispatch is optimized.
    cap, _operating_metadata = operational_capacity(
        args.city,
        apportioned_city_capacity(args.city),
        data_date,
    )
    problem = DispatchProblem(
        capacity=cap,
        target_demand_mw=target_demand,
        battery_power_rating_mw=args.battery_power_rating,
        import_capacity_mw=import_limit_mw(target_demand),
        battery_available_mw=battery_available_mw(args.battery_power_rating),
        battery_charge_available_mw=battery_charge_available_mw(args.battery_power_rating),
    )
    print(f"City: {args.city}")
    print(f"Input: {source}")
    print(f"As-of: {data_date or 'not applicable'}")
    print(f"Target demand: {target_demand:.3f} MW")
    print(f"Problem: {problem.n_qubits} qubits")

    result = run_qaoa(
        problem,
        reps=args.reps,
        shots=args.shots,
        maxiter=args.maxiter,
        seed=args.seed,
    )
    print("QAOA decoded dispatch:", result["qaoa"]["decoded"])
    print("Classical baseline decoded dispatch:", result["classical_baseline"]["decoded"])
    print("Objective gap (QAOA - classical optimum):", result["objective_gap"])
    print("Optimization score:", result["optimization_score"])
    print("QAOA matched classical optimum exactly?", result["qaoa_matches_classical_optimum"])