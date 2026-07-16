"""
Bin Packing: assign each item to exactly one of a fixed number of bins so
that no bin's capacity is exceeded, minimizing (here: just checking
feasibility for a fixed bin count) -- demonstrates categorical_var (one-hot
per item across bins) combined with a per-bin linear capacity <= constraint.
"""
import sys, os, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qubocompiler import Model

item_sizes = [4, 3, 2, 5]
n_bins = 2
capacity = 7
n_items = len(item_sizes)
bins = list(range(n_bins))

# independent ground truth: is a 3-bin packing feasible at all? (brute force)
def feasible_true(assignment):  # assignment: tuple of bin index per item
    loads = [0] * n_bins
    for item, b in enumerate(assignment):
        loads[b] += item_sizes[item]
    return all(load <= capacity for load in loads)

any_feasible_true = any(
    feasible_true(combo) for combo in itertools.product(bins, repeat=n_items)
)

m = Model("bin_packing")
item_bin = {i: m.categorical_var(f"item{i}", bins) for i in range(n_items)}  # one-hot per item

for b in bins:
    load = sum(item_sizes[i] * item_bin[i][b] for i in range(n_items))
    m.add_constraint(load <= capacity, name=f"bin_{b}_capacity")

m.minimize(sum(0 * item_bin[0][bins[0]] for _ in [0]))  # pure feasibility problem

qubo = m.compile()
print(f"qubocompiler qubits used: {qubo.n_qubits}")
assignment, energy, decoded = qubo.brute_force_optimum()

packing = {i: decoded[f"item{i}"] for i in range(n_items)}
loads = {b: sum(item_sizes[i] for i in range(n_items) if packing[i] == b) for b in bins}
print(f"Packing found: {packing}")
print(f"Bin loads: {loads} (capacity {capacity})")

feasible = all(load <= capacity for load in loads.values())
print(f"true instance is feasible with {n_bins} bins: {any_feasible_true}")
assert feasible == any_feasible_true, "MISMATCH with ground truth feasibility"
if feasible:
    print("PASS: found a valid packing within capacity.")
else:
    print("PASS: correctly could not find a feasible packing (none exists).")
