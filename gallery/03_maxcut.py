"""
Max-Cut: partition graph nodes into two sets maximizing the number (or total
weight) of edges crossing the partition -- a purely unconstrained quadratic
objective (no constraints at all), demonstrating that the pipeline reduces to
plain QUBO assembly + Ising translation when there's nothing to penalize.
"""
import sys, os, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qubocompiler import Model

edges = [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0), (0, 2, 2.0)]
nodes = sorted({v for e in edges for v in e[:2]})

# independent ground truth: brute force over all 2^n partitions
def cut_value(assignment):
    return sum(w for (u, v, w) in edges if assignment[u] != assignment[v])

best_true = max(
    (cut_value(dict(zip(nodes, combo))), combo)
    for combo in itertools.product((0, 1), repeat=len(nodes))
)

m = Model("maxcut")
x = [m.binary_var(f"n{v}") for v in nodes]
# x_u != x_v  <=>  x_u + x_v - 2*x_u*x_v == 1 when they differ, 0 when same
cut_expr = sum(w * (x[u] + x[v] - 2 * x[u] * x[v]) for (u, v, w) in edges)
m.maximize(cut_expr)

qubo = m.compile()
print(f"qubocompiler qubits used: {qubo.n_qubits} (no constraints -> no penalty terms at all)")
print(f"penalty report: {qubo.penalty_report()}  (empty, as expected)")

assignment, energy, decoded = qubo.brute_force_optimum()
found_cut = -energy
print(f"\nqubocompiler best cut value: {found_cut}")
print(f"true optimum (brute force): {best_true[0]}")
assert abs(found_cut - best_true[0]) < 1e-9, "SUBOPTIMAL"
print("PASS: matches the true max-cut value.")
