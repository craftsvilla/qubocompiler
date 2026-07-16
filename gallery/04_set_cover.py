"""
Set Cover: choose the fewest subsets from a given collection whose union
covers a universe of elements -- demonstrates several ">=" inequality
constraints (one per element) each with its own automatically-sized slack.
"""
import sys, os, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qubocompiler import Model

universe = list(range(6))  # elements 0..5
subsets = [
    {0, 1, 2},
    {2, 3},
    {3, 4, 5},
    {0, 4},
    {1, 5},
]

# independent ground truth: brute force over all subset selections
def covers(selection):
    covered = set()
    for i, take in enumerate(selection):
        if take:
            covered |= subsets[i]
    return covered == set(universe)

best_true = min(
    (sum(combo), combo)
    for combo in itertools.product((0, 1), repeat=len(subsets))
    if covers(combo)
)

m = Model("set_cover")
x = [m.binary_var(f"s{i}") for i in range(len(subsets))]
m.minimize(sum(x))  # fewest subsets

for e in universe:
    coverers = [x[i] for i, s in enumerate(subsets) if e in s]
    m.add_constraint(sum(coverers) >= 1, name=f"cover_elem_{e}")

qubo = m.compile()
qubo.print_penalty_report()
assignment, energy, decoded = qubo.brute_force_optimum()

chosen = [i for i in range(len(subsets)) if decoded[f"s{i}"] == 1]
covered = set().union(*(subsets[i] for i in chosen)) if chosen else set()

print(f"\nqubocompiler qubits used: {qubo.n_qubits}")
print(f"qubocompiler solution: subsets={chosen}  covers={sorted(covered)}")
print(f"true optimum (brute force): count={best_true[0]}  one optimal selection={[i for i,t in enumerate(best_true[1]) if t]}")
assert covered == set(universe), "INFEASIBLE: does not cover the universe"
assert len(chosen) == best_true[0], "SUBOPTIMAL"
print("PASS: feasible and matches the true minimum number of subsets.")
