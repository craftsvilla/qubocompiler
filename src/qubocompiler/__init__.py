"""
qubocompiler -- a general-purpose compiler from constrained discrete
optimization problems to QUBO / Ising Hamiltonians.

Implements the pipeline from "Toward a General Theory of QUBO Modeling:
Canonical Encodings, Exact Penalty Bounds, and Topological Translation":

    1. Encode  (Section 2): one-hot categorical selectors, logarithmic integer
       expansion -- via Model.binary_var / .integer_var / .categorical_var.
    2. Quadratize (Section 3): automatic Rosenberg reduction of any degree>2
       term, with ancilla sharing across repeated variable pairs.
    3. Penalize (Section 4): inequalities converted to equalities via an
       exactly-sized log-encoded slack variable; every constraint's penalty
       weight is computed from a *proven* sufficient bound (exact brute-force,
       an always-valid L1 interval bound, or the influence-based bound used by
       large-scale QUBO literature), never hand-tuned.
    4. Translate (Section 5): closed-form QUBO -> Ising (h, J, offset).

Quick start:

    from qubocompiler import Model

    m = Model("example")
    x = [m.integer_var(f"x{i}", 0, 3) for i in range(3)]
    m.minimize(sum(x[i]*x[i] for i in range(3)))
    m.add_constraint(sum(x) <= 5)

    qubo = m.compile()
    print(qubo.penalty_report())
    Q, offset = qubo.to_matrix()
    h, J, ising_offset = qubo.to_ising()
"""
from .expr import Expr, Constraint
from .model import Model
from .qubo import CompiledQUBO, PenaltyReport
from .variables import VariableRegistry, LogicalVarSpec

__all__ = [
    "Model",
    "Expr",
    "Constraint",
    "CompiledQUBO",
    "PenaltyReport",
    "VariableRegistry",
    "LogicalVarSpec",
]

__version__ = "0.1.0"
