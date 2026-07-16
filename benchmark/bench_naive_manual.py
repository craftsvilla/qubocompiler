"""
PyQUBO-style workflow emulation: PyQUBO ships a `Placeholder` for the
penalty weight and leaves picking its value to the user -- the documented
workflow is "try a value, solve, check feasibility by hand, adjust." We
could not install pyqubo in this sandbox (its build fetches Eigen via a
git clone that the sandbox's network policy blocks), so this reproduces
that manual-guess workflow directly with qubocompiler's own literal-lambda
`penalty_bound=<number>` escape hatch (see model.py, "no theorem, no
safety margin, no bound computation at all -- exactly mirrors picking a
constant by hand"), and compares it against `penalty_bound="auto"`.

Two common manual guesses are tested:
  - "naive-max": lambda = the single largest objective coefficient, with
    NO safety factor at all (a very natural first guess -- "make the
    penalty as big as my biggest reward").
  - "naive-small": lambda = 1 (an under-informed first guess for a
    normalized-looking objective).

Ground truth: exact DP knapsack optimum. Every QUBO is solved exactly via
fast_bruteforce so failures are attributable purely to the penalty choice.

Run with: python3 benchmark/bench_naive_manual.py
"""
import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from qubocompiler import Model
from fast_bruteforce import fast_bruteforce

MAX_QUBITS = 18


def dp_knapsack_optimum(weights, values, capacity):
    n = len(weights)
    dp = [0] * (capacity + 1)
    for i in range(n):
        for c in range(capacity, weights[i] - 1, -1):
            dp[c] = max(dp[c], dp[c - weights[i]] + values[i])
    return dp[capacity]


def solve(weights, values, capacity, n, penalty_bound):
    m = Model("knapsack")
    x = [m.binary_var(f"x{i}") for i in range(n)]
    m.maximize(sum(values[i] * x[i] for i in range(n)))
    m.add_constraint(sum(weights[i] * x[i] for i in range(n)) <= capacity, name="cap",
                      penalty_bound=penalty_bound)
    qubo = m.compile()
    if qubo.n_qubits > MAX_QUBITS:
        return None
    Q, offset = qubo.to_matrix()
    bits, energy = fast_bruteforce(Q, offset, qubo.n_qubits)
    bit_values = {i: b for i, b in enumerate(bits)}
    decoded = qubo.decode(bit_values)
    chosen = [i for i in range(n) if decoded[f"x{i}"] == 1]
    total_w = sum(weights[i] for i in chosen)
    total_v = sum(values[i] for i in chosen)
    lam = qubo.penalty_reports[0].lam
    return (total_w <= capacity), total_v, lam


def typical_instance(n, rnd):
    weights = [rnd.randint(1, 20) for _ in range(n)]
    values = [rnd.randint(1, 20) for _ in range(n)]
    capacity = max(1, int(sum(weights) * 0.5))
    return weights, values, capacity


def main():
    sizes = [6, 8, 10, 12]
    trials = 30
    print(f"{'n':>3} {'trials':>7} | {'naive-max ok':>13} {'avg lam':>9} | "
          f"{'naive-small ok':>15} {'avg lam':>9} | {'auto ok':>8} {'avg lam':>9}")
    for n in sizes:
        rnd = random.Random(5000 + n)
        counts = {"naive-max": [0, 0.0], "naive-small": [0, 0.0], "auto": [0, 0.0]}
        ran = 0
        for t in range(trials):
            weights, values, capacity = typical_instance(n, rnd)
            true_opt = dp_knapsack_optimum(weights, values, capacity)
            naive_max_lambda = max(values)          # no safety margin at all
            naive_small_lambda = 1.0                # under-informed guess

            results = {}
            skip = False
            for label, pb in [("naive-max", naive_max_lambda),
                               ("naive-small", naive_small_lambda),
                               ("auto", "auto")]:
                r = solve(weights, values, capacity, n, pb)
                if r is None:
                    skip = True
                    break
                results[label] = r
            if skip:
                continue
            ran += 1
            for label, (feasible, val, lam) in results.items():
                ok = feasible and val == true_opt
                counts[label][0] += 1 if ok else 0
                counts[label][1] += lam
        if ran == 0:
            continue
        nm_ok, nm_lam = counts["naive-max"]
        ns_ok, ns_lam = counts["naive-small"]
        au_ok, au_lam = counts["auto"]
        print(f"{n:>3} {ran:>7} | {nm_ok:>6}/{ran:<5} {nm_lam/ran:>9.1f} | "
              f"{ns_ok:>8}/{ran:<5} {ns_lam/ran:>9.1f} | {au_ok:>3}/{ran:<3} {au_lam/ran:>9.1f}")


if __name__ == "__main__":
    main()
