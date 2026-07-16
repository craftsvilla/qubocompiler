"""
Reproduces the fully-worked example from "Toward a General Theory of QUBO
Modeling," Section 4: a 3-asset, budget-constrained portfolio problem.

Run with:  python3 examples/portfolio_example.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qubocompiler import Model

Sigma = [
    [4.0, 1.0, 0.5],
    [1.0, 3.0, 0.8],
    [0.5, 0.8, 2.0],
]
mu = [0.8, 0.5, 0.3]
alpha = 35.0
c = [2, 3, 1]
B = 8

m = Model("portfolio")
X = [m.integer_var(f"X{i}", 0, 3) for i in range(3)]

risk = sum(Sigma[i][j] * X[i] * X[j] for i in range(3) for j in range(3))
ret = sum(mu[i] * X[i] for i in range(3))
m.minimize(risk - alpha * ret)

budget = sum(c[i] * X[i] for i in range(3))
m.add_constraint(budget <= B, name="budget")

qubo = m.compile()

print(f"Compiled QUBO uses {qubo.n_qubits} qubits.")
print("\nPenalty report:")
qubo.print_penalty_report()

Q, offset = qubo.to_matrix()
print(f"\nQ has {len(Q)} nonzero entries, offset = {offset:.4f}")

h, J, ising_offset = qubo.to_ising()
print(f"Ising form: {len(h)} local fields, {len(J)} couplings, offset = {ising_offset:.4f}")

assignment, energy, decoded = qubo.brute_force_optimum()
print(f"\nBrute-force ground state (verification only, not a production solver):")
print(f"  X = {[decoded[f'X{i}'] for i in range(3)]}")
print(f"  f(X) = {energy:.4f}")
print(f"  budget used = {sum(c[i]*decoded[f'X{i}'] for i in range(3))} (limit {B})")
