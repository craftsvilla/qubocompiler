"""
Head-to-head benchmark #2: a MULTI-constraint problem (2-dimensional
knapsack: a weight cap AND an independent volume cap, on the same item
set), where the two constraints' coefficients live on deliberately
different scales. This is the setting our own development turned up a
real bug in (see tests/test_multi_constraint.py) -- a single global
penalty weight has to be big enough for the constraint that needs the
most, and dimod's `cqm_to_bqm` applies one Lagrange multiplier, derived
from the objective's largest single bias, to every constraint in the
model. qubocompiler's 'auto' mode instead derives, per compile, a bound
from the theorem (dominate the true achievable objective range), and
that bound is by construction correct for every constraint at once
without needing per-constraint hand-tuning.

Every resulting QUBO/BQM is solved EXACTLY (benchmark/fast_bruteforce.py),
and ground truth comes from an independent brute-force DP-free enumeration
over item subsets (small n), so any observed failure is attributable
purely to the penalty weight, not solver imperfection.

Run with: python3 benchmark/bench_dimod_2dknapsack.py
"""
import sys, os, random, time, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from qubocompiler import Model
import dimod
from fast_bruteforce import fast_bruteforce

MAX_QUBITS = 18


def true_optimum_2d(weights, volumes, values, wcap, vcap):
    n = len(weights)
    best = 0
    for mask in range(1 << n):
        w = v = val = 0
        for i in range(n):
            if mask & (1 << i):
                w += weights[i]
                v += volumes[i]
                val += values[i]
        if w <= wcap and v <= vcap:
            best = max(best, val)
    return best


def solve_qubocompiler(weights, volumes, values, wcap, vcap, n):
    m = Model("knap2d")
    x = [m.binary_var(f"x{i}") for i in range(n)]
    m.maximize(sum(values[i] * x[i] for i in range(n)))
    m.add_constraint(sum(weights[i] * x[i] for i in range(n)) <= wcap, name="wcap")
    m.add_constraint(sum(volumes[i] * x[i] for i in range(n)) <= vcap, name="vcap")
    qubo = m.compile(penalty_bound="auto")
    if qubo.n_qubits > MAX_QUBITS:
        return None
    Q, offset = qubo.to_matrix()
    bits, energy = fast_bruteforce(Q, offset, qubo.n_qubits)
    bit_values = {i: b for i, b in enumerate(bits)}
    decoded = qubo.decode(bit_values)
    chosen = [i for i in range(n) if decoded[f"x{i}"] == 1]
    total_w = sum(weights[i] for i in chosen)
    total_vol = sum(volumes[i] for i in chosen)
    total_val = sum(values[i] for i in chosen)
    feasible = total_w <= wcap and total_vol <= vcap
    return feasible, total_val, qubo.n_qubits


def solve_dimod_default(weights, volumes, values, wcap, vcap, n):
    cqm = dimod.ConstrainedQuadraticModel()
    xs = [dimod.Binary(f"x{i}") for i in range(n)]
    cqm.set_objective(-sum(values[i] * xs[i] for i in range(n)))
    cqm.add_constraint(sum(weights[i] * xs[i] for i in range(n)) <= wcap, label="wcap")
    cqm.add_constraint(sum(volumes[i] * xs[i] for i in range(n)) <= vcap, label="vcap")
    bqm, invert = dimod.cqm_to_bqm(cqm)  # default lagrange_multiplier, shared across both constraints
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
    total_vol = sum(volumes[i] for i in chosen)
    total_val = sum(values[i] for i in chosen)
    feasible = total_w <= wcap and total_vol <= vcap
    return feasible, total_val, bqm.num_variables


def run_experiment(label, instance_fn, sizes, trials):
    print(f"\n=== Experiment: {label} ===")
    print(f"{'n':>3} {'ran':>5} | {'qubocompiler ok':>16} | {'dimod-default ok':>17}")
    results = []
    for n in sizes:
        rnd = random.Random(3000 + n)
        qc_ok, dm_ok, ran = 0, 0, 0
        for t in range(trials):
            weights, volumes, values, wcap, vcap = instance_fn(n, rnd)
            true_opt = true_optimum_2d(weights, volumes, values, wcap, vcap)
            qc = solve_qubocompiler(weights, volumes, values, wcap, vcap, n)
            dm = solve_dimod_default(weights, volumes, values, wcap, vcap, n)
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


def mismatched_scale_instance(n, rnd):
    # The weight constraint's coefficients are ~100x the volume constraint's,
    # so a single shared Lagrange multiplier (dimod's cqm_to_bqm default)
    # must be large enough for the weight constraint's scale while the
    # volume constraint's own scale is comparatively tiny -- exactly the
    # cross-constraint scale mismatch a *global* penalty struggles with.
    weights = [rnd.randint(50, 150) for _ in range(n)]
    volumes = [rnd.randint(1, 5) for _ in range(n)]
    values = [rnd.randint(1, 10) for _ in range(n)]
    wcap = max(1, int(sum(weights) * 0.5))
    vcap = max(1, int(sum(volumes) * 0.5))
    return weights, volumes, values, wcap, vcap


def main():
    t0 = time.time()
    r1 = run_experiment("mismatched-scale 2D knapsack (weight >> volume coefficients)",
                         mismatched_scale_instance, sizes=[4, 5, 6, 7, 8], trials=30)

    print("\n" + "=" * 70)
    print("SUMMARY (feasible AND value == true optimum, % of runnable trials)")
    for label, results in [("mismatched-scale 2D knapsack", r1)]:
        print(f"\n{label}:")
        for n, ran, qc_ok, dm_ok in results:
            if ran == 0:
                continue
            print(f"  n={n:2d}: qubocompiler {100*qc_ok/ran:5.1f}%   dimod-default {100*dm_ok/ran:5.1f}%")
    print(f"\n(total runtime: {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
