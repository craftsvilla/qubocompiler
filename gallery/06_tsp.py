"""
Traveling Salesman Problem (small): visit every city exactly once and return
to the start, minimizing total distance -- the classic double one-hot QUBO
(Lucas, 2014): one categorical_var per city (which position it's visited in)
crossed with the implied per-position uniqueness, plus the tour-distance
objective. Demonstrates two independent families of one-hot constraints
interacting through a shared objective.
"""
import sys, os, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qubocompiler import Model

# 4 cities, symmetric distance matrix
dist = [
    [0, 10, 15, 20],
    [10, 0, 35, 25],
    [15, 35, 0, 30],
    [20, 25, 30, 0],
]
n = len(dist)
positions = list(range(n))

# independent ground truth: brute force over all tours (fix city 0 first to cut symmetry)
def tour_length(perm):
    return sum(dist[perm[i]][perm[(i + 1) % n]] for i in range(n))

best_true = min(
    tour_length((0,) + perm) for perm in itertools.permutations(range(1, n))
)

m = Model("tsp")
# city_pos[c][p] = 1 if city c is visited at position p (one-hot per city over positions)
city_pos = {c: m.categorical_var(f"city{c}", positions) for c in range(n)}

# position uniqueness: each position must be occupied by exactly one city
for p in positions:
    m.add_constraint(sum(city_pos[c][p] for c in range(n)).eq(1), name=f"position_{p}_unique")

# objective: sum of distances between consecutively-positioned cities
objective = 0
for c1 in range(n):
    for c2 in range(n):
        if c1 == c2:
            continue
        for p in positions:
            p_next = (p + 1) % n
            objective = objective + dist[c1][c2] * city_pos[c1][p] * city_pos[c2][p_next]
m.minimize(objective)

qubo = m.compile()
print(f"qubocompiler qubits used: {qubo.n_qubits}")
assignment, energy, decoded = qubo.brute_force_optimum()

tour = sorted(range(n), key=lambda c: decoded[f"city{c}"])
print(f"Tour found (by position): {tour}")
print(f"qubocompiler tour length: {energy}")
print(f"true optimal tour length (brute force): {best_true}")
assert abs(energy - best_true) < 1e-6, "SUBOPTIMAL"
print("PASS: matches the true optimal tour length.")
