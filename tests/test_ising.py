import random
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qubocompiler.expr import Expr
from qubocompiler.ising import qubo_to_ising


def test_ising_energy_matches_qubo_energy_on_random_bitstrings():
    rnd = random.Random(0)
    n = 6
    Q = {}
    for i in range(n):
        Q[(i, i)] = rnd.uniform(-5, 5)
        for j in range(i + 1, n):
            Q[(i, j)] = rnd.uniform(-3, 3)
    offset = 1.234

    h, J, ising_offset = qubo_to_ising(Q, offset)

    for _ in range(50):
        bits = [rnd.randint(0, 1) for _ in range(n)]
        qubo_energy = offset
        for (i, j), c in Q.items():
            if i == j:
                qubo_energy += c * bits[i]
            else:
                qubo_energy += c * bits[i] * bits[j]

        spins = [1 - 2 * b for b in bits]  # z = 1 - 2x
        ising_energy = ising_offset
        for i, hi in h.items():
            ising_energy += hi * spins[i]
        for (i, j), Jij in J.items():
            ising_energy += Jij * spins[i] * spins[j]

        assert abs(qubo_energy - ising_energy) < 1e-9
