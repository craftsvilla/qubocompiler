"""
A cardinality-constrained selection problem (choose exactly K of n assets to
minimize risk) -- the same problem family as the large-scale portfolio-
optimization case study in the paper's Applications section. Demonstrates
choosing between the 'exact' / 'l1' / 'influence' / 'auto' penalty-bound
modes and shows how the penalty report differs between them.

Run with:  python3 examples/cardinality_example.py
"""
import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qubocompiler import Model

random.seed(7)
n, K = 8, 3
Q = [[0.0] * n for _ in range(n)]
for i in range(n):
    for j in range(i + 1, n):
        v = random.uniform(-1, 1)
        Q[i][j] = Q[j][i] = v

for mode in ["exact", "l1", "influence", "auto"]:
    m = Model(f"cardinality_{mode}")
    x = [m.binary_var(f"a{i}") for i in range(n)]
    obj = sum(Q[i][j] * x[i] * x[j] for i in range(n) for j in range(i + 1, n))
    m.minimize(obj)
    m.add_constraint(sum(x).eq(K), name="cardinality", penalty_bound=mode)

    qubo = m.compile()
    report = qubo.penalty_report()[0]
    assignment, energy, decoded = qubo.brute_force_optimum()
    selected = [i for i in range(n) if assignment[i] == 1]
    print(f"mode={mode:10s}  lambda={report.lam:10.3f}  bound={report.bound_value:10.3f}  "
          f"selected={selected}  energy={energy:.4f}  count={len(selected)}")
