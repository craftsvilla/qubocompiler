"""
Head-to-head benchmark: qubocompiler's 'auto' proven penalty bound vs dimod's
official automatic default (`dimod.cqm_to_bqm`'s `lagrange_multiplier`,
defaults to "10x the largest bias in the objective"). Both are "automatic,
no manual tuning" competitors -- the fair, apples-to-apples comparison.

Every resulting QUBO/BQM is solved EXACTLY, via a numpy-vectorized brute
force (benchmark/fast_bruteforce.py, not part of the core library), so any
observed failure is attributable purely to the penalty weight being
insufficient, not to solver imperfection.

Two experiments:
  1. "typical" random 0/1 knapsack instances.
  2. "uniform-value" instances (many items of equal value) -- constructed to
     stress dimod's heuristic, which scales with the single largest objective
     coefficient rather than the aggregate achievable objective range.

Ground truth for every instance comes from classical dynamic programming,
independent of either QUBO library.

Run with: python3 benchmark/bench_dimod_knapsack.py
"""
import sys, os, random, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from qubocompiler import Model
import dimod
from fast_bruteforce import fast_bruteforce

MAX_QUBITS = 18


def dp_knapsack_optimum(weights, values, capacity):
    n = len(weights)
    dp = [0] * (capacity + 1)
    for i in range(n):
        for c in range(capacity, weights[i] - 1, -1):
            dp[c] = max(dp[c], dp[c - weights[i]] + values[i])
    return dp[capacity]


def solve_qubocompiler(weights, values, capacity, n):
    m = Model("knapsack")
    x = [m.binary_var(f"x{i}") for i in range(n)]
    m.maximize(sum(values[i] * x[i] for i in range(n)))
    m.add_constraint(sum(weights[i] * x[i] for i in range(n)) <= capacity, name="cap")
    qubo = m.compile(penalty_bound="auto")
    if qubo.n_qubits > MAX_QUBITS:
        return None
    Q, offset = qubo.to_matrix()
    bits, energy = fast_bruteforce(Q, offset, qubo.n_qubits)
    bit_values = {i: b for i, b in enumerate(bits)}
    decoded = qubo.decode(bit_values)
    chosen = [i for i in range(n) if decoded[f"x{i}"] == 1]
    total_w = sum(weights[i] for i in chosen)
    total_v = sum(values[i] for i in chosen)
    return (total_w <= capacity), total_v, qubo.n_qubits


def solve_dimod_default(weights, values, capacity, n):
    cqm = dimod.ConstrainedQuadraticModel()
    xs = [dimod.Binary(f"x{i}") for i in range(n)]
    cqm.set_objective(-sum(values[i] * xs[i] for i in range(n)))
    cqm.add_constraint(sum(weights[i] * xs[i] for i in range(n)) <= capacity, label="cap")
    bqm, invert = dimod.cqm_to_bqm(cqm)  # default lagrange_multiplier
    if bqm.num_variables > MAX_QUBITS:
        return None
    var_list = list(bqm.variables)
    var_index = {v: i for i, v in enumerate(var_list)}
    Q_named, offset = bqm.to_qubo()
    Q = {}
    for (u, v), c in Q_named.items():
        i, j = var_index[u], var_index[v]
        key = (i, j) if i <= j else (j, i)
        Q[key] = Q.get(key, 0.0) + c
    bits, energy = fast_bruteforce(Q, offset, len(var_list))
    sample = {var_list[k]: bits[k] for k in range(len(var_list))}
    decoded = invert(sample)
    chosen = [i for i in range(n) if int(decoded[f"x{i}"]) == 1]
    total_w = sum(weights[i] for i in chosen)
    total_v = sum(values[i] for i in chosen)
    return (total_w <= capacity), total_v, bqm.num_variables


def run_experiment(label, instance_fn, sizes, trials):
    print(f"\n=== Experiment: {label} ===")
    print(f"{'n':>3} {'ran':>5} | {'qubocompiler ok':>16} | {'dimod-default ok':>17}")
    results = []
    for n in sizes:
        rnd = random.Random(2000 + n)
        qc_ok, dm_ok, ran = 0, 0, 0
        for t in range(trials):
            weights, values, capacity = instance_fn(n, rnd)
            true_opt = dp_knapsack_optimum(weights, values, capacity)
            qc = solve_qubocompiler(weights, values, capacity, n)
            dm = solve_dimod_default(weights, values, capacity, n)
            if qc is None or dm is None:
                continue
            ran += 1
            qc_feasible, qc_val, _ = qc
            dm_feasible, dm_val, _ = dm
            if qc_feasible and qc_val == true_opt:
                qc_ok += 1
            if dm_feasible and dm_val == true_opt:
                dm_ok += 1
        results.append((n, ran, qc_ok, dm_ok))
        print(f"{n:>3} {ran:>5} | {qc_ok:>10}/{ran:<5} | {dm_ok:>10}/{ran:<5}", flush=True)
    return results


def typical_instance(n, rnd):
    weights = [rnd.randint(1, 20) for _ in range(n)]
    values = [rnd.randint(1, 20) for _ in range(n)]
    capacity = max(1, int(sum(weights) * 0.5))
    return weights, values, capacity


def uniform_value_instance(n, rnd):
    values = [10] * n
    weights = [rnd.randint(3, 7) for _ in range(n)]
    capacity = max(1, int(sum(weights) * 0.55))
    return weights, values, capacity


def unit_weight_instance(n, rnd):
    # Every item costs exactly 1 unit of capacity (a pure cardinality knapsack:
    # "pick the best-value k-of-n items"). This maximizes the number of
    # near-boundary combinations at a fixed residual, the scenario where a
    # heuristic keyed to the single largest objective coefficient is most
    # likely to be caught short by the *aggregate* achievable objective range.
    values = [rnd.randint(1, 10) for _ in range(n)]
    weights = [1] * n
    capacity = max(1, n // 2)
    return weights, values, capacity


def tight_uniform_instance(n, rnd):
    # Same equal-value construction as uniform_value_instance, but a tighter
    # capacity fraction (more items are "almost in"), and finer-grained
    # integer weights so more distinct residual amounts are reachable.
    values = [10] * n
    weights = [rnd.randint(2, 9) for _ in range(n)]
    capacity = max(1, int(sum(weights) * 0.35))
    return weights, values, capacity


def main():
    t0 = time.time()
    r1 = run_experiment("typical random knapsack instances", typical_instance,
                         sizes=[4, 6, 8, 10], trials=10)
    r2 = run_experiment("uniform-value (adversarial) instances", uniform_value_instance,
                         sizes=[8, 10, 12, 14], trials=10)
    r3 = run_experiment("unit-weight cardinality instances", unit_weight_instance,
                         sizes=[8, 10, 12, 14], trials=30)
    r4 = run_experiment("tight uniform-value instances", tight_uniform_instance,
                         sizes=[8, 10, 12, 14], trials=30)

    print("\n" + "=" * 70)
    print("SUMMARY (feasible AND value == true DP optimum, % of runnable trials)")
    for label, results in [("typical", r1), ("uniform-value", r2),
                           ("unit-weight", r3), ("tight uniform-value", r4)]:
        print(f"\n{label}:")
        for n, ran, qc_ok, dm_ok in results:
            if ran == 0:
                continue
            print(f"  n={n:2d}: qubocompiler {100*qc_ok/ran:5.1f}%   dimod-default {100*dm_ok/ran:5.1f}%")
    print(f"\n(total runtime: {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
