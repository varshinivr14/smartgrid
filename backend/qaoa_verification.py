"""
Is QAOA really finding the optimum, or just getting lucky?  (v2 of qaoa_verification.py)

For every instance (city + target demand) it runs several QAOA settings, several times each, and reports:

  matched          the best bitstring SEEN IN ANY EVALUATION of the run equals an exact optimum.
                   (Qiskit's best_measurement is a best-of-all-samples, so this is comparable to random
                   search with the same sample budget, NOT a statement about the final circuit.)
  P_optimum        exact probability that the FINAL circuit measures an optimal bitstring, SUMMED over all
                   optimal bitstrings (ties happen: a zero-capacity source leaves an inert qubit, so Delhi and
                   Kolkata have 2 optima). Uniform guessing gives n_optimal / 2^n_qubits.
  lift_vs_uniform  P_optimum / uniform.  ~1 means the circuit is no better than guessing.
  approx_ratio     (mean cost under uniform - expected cost of the final state) / (uniform - optimum):
                   0 = uniform guessing, 1 = always the optimum.
  random_search_hit  chance that plain random sampling with the SAME number of samples finds an optimum.

Changes from v1 (each checked on a 12-qubit problem with a known answer):
  1. P_optimum sums over ALL optimal bitstrings. v1 used only the first one while uniform_P counted all of them,
     understating lift by n_optimal x for tied cities.
  2. The sampler is NOT seeded. With an integer seed, every evaluation reuses the same random numbers: repeated
     evaluations returned IDENTICAL samples, even for parameters shifted by 0.001, so evaluations x shots
     overstated how many independent samples QAOA drew. Reproducibility now comes from --seed (initial point)
     and --repeats.
  3. --repeats runs each setting several times; summaries use a bootstrap over INSTANCES (a repeat of the same
     problem is not an independent observation), so differences between settings come with confidence intervals.
  4. approx_ratio added (does not depend on hitting one exact bitstring).

Run from the repository root, in the backend virtual environment:
    python backend\\qaoa_verification.py --repeats 5
    python backend\\qaoa_verification.py --results quantum_optimization\\scripts\\qaoa_instances.csv --repeats 3
    python backend\\qaoa_verification.py --configs 0,1          # subset of settings
Input: a CSV with columns city,target_demand_mw (one row per instance; many days per city is better than one).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qiskit.circuit.library import QAOAAnsatz  # noqa: E402
from qiskit.primitives import Sampler  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402
from qiskit_algorithms import QAOA  # noqa: E402
from qiskit_algorithms.optimizers import COBYLA  # noqa: E402
from qiskit_algorithms.utils import algorithm_globals  # noqa: E402

from app.quantum.classical_solver import solve_exact_brute_force  # noqa: E402
from app.quantum.hamiltonian_builder import (  # noqa: E402
    DispatchProblem, build_qubo, qubo_objective, qubo_to_ising,
)
from app.quantum.population_data import apportioned_city_capacity  # noqa: E402
from app.quantum.operational_constraints import (  # noqa: E402
    battery_available_mw,
    battery_charge_available_mw,
    import_limit_mw,
    operational_capacity,
)
from app.quantum.qaoa_optimizer import build_qiskit_operator  # noqa: E402

CONFIGS = [  # (label, reps, maxiter, shots)
    ("API default  p=1, 5 iters, 128 shots", 1, 5, 128),
    ("stronger     p=1, 100 iters, 512 shots", 1, 100, 512),
    ("deeper       p=2, 100 iters, 512 shots", 2, 100, 512),
]


def instance_ci(df: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0):
    """Mean of `col` with a 95% bootstrap interval over INSTANCES (repeats of one instance are averaged first)."""
    per_inst = df.groupby(["city", "target_mw"])[col].mean().to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    boots = rng.choice(per_inst, size=(n_boot, len(per_inst)), replace=True).mean(axis=1)
    return per_inst.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "quantum_optimization" / "scripts"
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=scripts_dir / "optimization_results_all_cities.csv",
                    help="CSV with city and target_demand_mw columns (one row per instance).")
    ap.add_argument("--output", type=Path, default=scripts_dir / "qaoa_verification.csv")
    ap.add_argument("--battery", type=float, default=100.0, help="battery power rating used in the runs (MW)")
    ap.add_argument("--seed", type=int, default=42, help="base seed for QAOA's initial point (repeat r uses seed+r)")
    ap.add_argument("--repeats", type=int, default=5, help="independent QAOA runs per instance and setting")
    ap.add_argument("--configs", default="0,1,2", help="comma-separated indices into CONFIGS")
    args = ap.parse_args()

    if not args.results.exists():
        raise SystemExit(f"Results CSV not found: {args.results}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    chosen = [CONFIGS[int(i)] for i in args.configs.split(",")]

    cases = pd.read_csv(args.results)[["city", "target_demand_mw"]]
    out = []
    for _, row in cases.iterrows():
        city, demand = row["city"], float(row["target_demand_mw"])
        capacity, operating_metadata = operational_capacity(city, apportioned_city_capacity(city))
        problem = DispatchProblem(
            capacity=capacity,
            target_demand_mw=demand,
            battery_power_rating_mw=args.battery,
            import_capacity_mw=import_limit_mw(demand),
            battery_available_mw=battery_available_mw(args.battery),
            battery_charge_available_mw=battery_charge_available_mw(args.battery),
        )
        Q, n = build_qubo(problem), problem.n_qubits
        op = build_qiskit_operator(qubo_to_ising(Q)[0], n)
        best_val = solve_exact_brute_force(problem, Q)["objective_value"]

        # Index s <-> bits x[i] = (s >> i) & 1 <-> qubit i, the same convention Qiskit uses for statevectors.
        all_x = np.array([[(s >> i) & 1 for i in range(n)] for s in range(2 ** n)])
        vals = np.array([qubo_objective(Q, x) for x in all_x])
        opt_states = np.flatnonzero(vals <= best_val + 1e-6)
        opt_keys = [format(int(s), f"0{n}b") for s in opt_states]      # qiskit label: qubit 0 is the rightmost char
        n_optimal = len(opt_states)
        uniform = n_optimal / 2 ** n
        uniform_cost = float(vals.mean())

        for label, reps, maxiter, shots in chosen:
            for rep in range(args.repeats):
                algorithm_globals.random_seed = args.seed + rep
                res = QAOA(sampler=Sampler(options={"shots": shots}),          # unseeded: independent samples
                           optimizer=COBYLA(maxiter=maxiter), reps=reps).compute_minimum_eigenvalue(op)
                bits = res.best_measurement["bitstring"].zfill(n)
                x = np.array([int(b) for b in bits[::-1]])
                matched = abs(qubo_objective(Q, x) - best_val) < 1e-6
                sv = Statevector(QAOAAnsatz(op, reps=reps).assign_parameters(res.optimal_point))
                p_opt = sum(sv.probabilities_dict().get(k, 0.0) for k in opt_keys)
                expected_cost = float(sv.probabilities() @ vals)
                denom = uniform_cost - best_val
                budget = res.cost_function_evals * shots
                out.append({"city": city, "target_mw": demand, "repeat": rep, "n_qubits": n,
                            "n_optimal": n_optimal, "weather_source": operating_metadata["weather_source"],
                            "config": label, "matched": bool(matched),
                            "P_optimum": p_opt, "uniform_P": uniform, "lift_vs_uniform": p_opt / uniform,
                            "approx_ratio": (uniform_cost - expected_cost) / denom if denom > 0 else np.nan,
                            "random_search_hit": 1 - (1 - uniform) ** budget, "samples_used": budget})
        print(f"{city} @ {demand:.1f} MW done", flush=True)

    df = pd.DataFrame(out)
    df.to_csv(args.output, index=False)
    print(f"\nSaved per-run CSV to: {args.output.resolve()}")

    print(f"\nQubits: {sorted(df.n_qubits.unique())}  ->  {2 ** int(df.n_qubits.iloc[0])} bitstrings; "
          f"instances: {df.groupby(['city', 'target_mw']).ngroups}; runs per instance and setting: {args.repeats}")
    rows = []
    for cfg, g in df.groupby("config", sort=False):
        r = {"config": cfg, "instances": g.groupby(["city", "target_mw"]).ngroups, "runs": len(g)}
        for col, name in (("matched", "matched_rate"), ("random_search_hit", "random_search_hit"),
                          ("lift_vs_uniform", "lift"), ("approx_ratio", "approx_ratio")):
            m, lo, hi = instance_ci(g.assign(**{col: g[col].astype(float)}), col)
            r[name] = f"{m:.3f} [{lo:.3f}, {hi:.3f}]"
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(args.output.with_name(args.output.stem + "_summary.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print("\n=== Summary by setting: mean [95% bootstrap CI over instances] ===")
    print(summ.to_string(index=False))
    print("\nHow to read it:\n"
          "  lift ~ 1 (CI containing 1)  : the final circuit is no better than uniform guessing at finding the optimum.\n"
          "  matched_rate vs random_search_hit: matched is best-of-all-samples, so it should be compared with the\n"
          "                                 random-search column, which has the same sample budget.\n"
          "  approx_ratio > 0              : the final state has lower expected cost than uniform guessing (1 = optimal).\n"
          "  Do not rank settings whose intervals overlap.")


if __name__ == "__main__":
    main()