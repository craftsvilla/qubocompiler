"""
Graph coloring: assign each node one of K colors such that no edge connects
two same-colored nodes -- demonstrates categorical_var (one-hot, auto-adds
the sum-to-one constraint via the general constraint machinery) combined with
a conflict term added directly to the objective.

Design note: the "no shared color across an edge" condition is naturally
already a nonnegative 0/1 quantity (sum_c x_u[c]*x_v[c] is 0 or 1, never
needs squaring to become a valid penalty) -- so unlike the generic <=/>=/==
constraint path (which squares a residual and can turn an already-quadratic
expression into a degree-4 one), this is folded directly into the objective.
This is the standard graph-coloring QUBO construction (Lucas, 2014) and a
good illustration of when to reach for `add_constraint` vs. just building the
penalty term by hand with ordinary Expr arithmetic.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qubocompiler import Model

# a 5-cycle plus one chord (needs 3 colors; a small non-trivial instance)
edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)]
nodes = sorted({v for e in edges for v in e})
K = 3
colors = list(range(K))
CONFLICT_WEIGHT = 2.0  # only needs to be positive: minimizing conflict count to 0 is the whole objective

m = Model("coloring")
color_of = {v: m.categorical_var(f"n{v}", colors) for v in nodes}  # auto one-hot constraint per node

conflict = sum(
    color_of[u][c] * color_of[v][c]
    for (u, v) in edges
    for c in colors
)
m.minimize(CONFLICT_WEIGHT * conflict)

qubo = m.compile()
assignment, energy, decoded = qubo.brute_force_optimum()

coloring = {v: decoded[f"n{v}"] for v in nodes}
print(f"qubocompiler qubits used: {qubo.n_qubits}")
print(f"Coloring found: {coloring}")

violations = [(u, v) for (u, v) in edges if coloring[u] == coloring[v]]
print(f"Edge violations: {violations}")
assert not violations, "INVALID COLORING"
print("PASS: valid proper 3-coloring found.")
