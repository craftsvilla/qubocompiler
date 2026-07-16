"""
0/1 Knapsack: choose a subset of items maximizing value subject to a weight
capacity -- demonstrates binary_var + a single linear inequality constraint
(automatic exact slack sizing, Section 2.2/4.3).
"""
import sys, os, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qubocompiler import Model

weights = [2, 3, 4, 5, 9, 7, 1]
values  = [3, 4, 5, 8, 10, 6, 1]
capacity = 15
n = len(weights)

# independent ground truth (brute force on the ORIGINAL problem, no QUBO involved)
best_true = max(
    (sum(v for v, take in zip(values, combo) if take),
     tuple(i for i, take in enumerate(combo) if take))
    for combo in itertools.product((0, 1), repeat=n)
    if sum(w for w, take in zip(weights, combo) if take) <= capacity
)

m = Model("knapsack")
x = [m.binary_var(f"item{i}") for i in range(n)]
m.maximize(sum(values[i] * x[i] for i in range(n)))
m.add_constraint(sum(weights[i] * x[i] for i in range(n)) <= capacity, name="capacity")

qubo = m.compile()
assignment, energy, decoded = qubo.brute_force_optimum()
chosen = [i for i in range(n) if decoded[f"item{i}"] == 1]
total_value = sum(values[i] for i in chosen)
total_weight = sum(weights[i] for i in chosen)

print(f"qubocompiler qubits used: {qubo.n_qubits}")
qubo.print_penalty_report()
print(f"\nqubocompiler solution: items={chosen}  value={total_value}  weight={total_weight}/{capacity}")
print(f"true optimum (brute force on original problem): value={best_true[0]}  items={list(best_true[1])}")
assert total_weight <= capacity, "INFEASIBLE"
assert total_value == best_true[0], "SUBOPTIMAL"
print("PASS: feasible and matches the true optimum.")
