"""
The compiled result object: the QUBO matrix, its penalty-derivation report,
Ising translation, and a decode() helper to map a solved bitstring back to the
user's original variables.
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from .expr import Expr
from .ising import qubo_to_ising
from .variables import VariableRegistry


@dataclass
class PenaltyReport:
    name: str
    relation: str
    lam: float
    bound_mode: str
    bound_value: float

    def __repr__(self):
        return (f"[{self.name}] {self.relation} 0  ->  lambda={self.lam:.6g} "
                f"(bound mode={self.bound_mode!r}, threshold={self.bound_value:.6g})")


class CompiledQUBO:
    def __init__(
        self,
        Q: Dict[Tuple[int, int], float],
        offset: float,
        registry: VariableRegistry,
        penalty_reports: List[PenaltyReport],
        sense: str = "min",
    ):
        self.Q = Q
        self.offset = offset
        self.registry = registry
        self.penalty_reports = penalty_reports
        self.sense = sense  # "min" or "max" (as originally requested; Q always encodes a minimization)

    @property
    def n_qubits(self) -> int:
        return self.registry.n_qubits

    # ---- output formats -------------------------------------------------------
    def to_matrix(self):
        """Return (Q_dict, offset). Q_dict maps (i,j) with i<=j to coefficients."""
        return dict(self.Q), self.offset

    def to_dense(self):
        """Return (numpy array, offset). Requires numpy."""
        import numpy as np
        n = self.n_qubits
        M = np.zeros((n, n))
        for (i, j), c in self.Q.items():
            M[i, j] = c
        return M, self.offset

    def to_ising(self):
        """Return (h, J, offset) for H = sum h_i Z_i + sum_{i<j} J_ij Z_i Z_j + offset."""
        return qubo_to_ising(self.Q, self.offset)

    def penalty_report(self) -> List[PenaltyReport]:
        return list(self.penalty_reports)

    def print_penalty_report(self):
        for r in self.penalty_reports:
            print(r)

    # ---- evaluation / decoding --------------------------------------------
    def evaluate(self, bit_values: Dict[int, int]) -> float:
        total = self.offset
        for (i, j), c in self.Q.items():
            if i == j:
                total += c * bit_values[i]
            else:
                total += c * bit_values[i] * bit_values[j]
        return total

    def decode(self, bit_values: Dict[int, int]) -> Dict[str, object]:
        """Map a full qubit assignment back to the user's original variables
        (integers, categorical selections, binaries) -- ignores ancilla qubits."""
        return self.registry.decode_all(bit_values)

    def brute_force_optimum(self, max_qubits: int = 20):
        """Verification utility (NOT a general-purpose solver): exhaustively
        search all 2**n_qubits assignments and return
        (best_bit_values, best_energy, decoded_variables).
        Intended for validating small models the same way this library's own
        test suite and the underlying paper validate every claim -- not for
        production-scale problem solving."""
        n = self.n_qubits
        if n > max_qubits:
            raise ValueError(
                f"brute_force_optimum: {n} qubits exceeds max_qubits={max_qubits}. "
                "This is a verification utility for small instances only; use an "
                "external solver (annealer, QAOA, MIP) for larger problems."
            )
        indices = list(range(n))
        best = None
        for bits in itertools.product((0, 1), repeat=n):
            assignment = dict(zip(indices, bits))
            e = self.evaluate(assignment)
            if best is None or e < best[1]:
                best = (assignment, e)
        assignment, energy = best
        return assignment, energy, self.decode(assignment)
