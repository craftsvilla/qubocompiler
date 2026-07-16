"""
Canonical domain encodings (Section 2 of "Toward a General Theory of QUBO
Modeling"): the categorical one-hot selector and the logarithmic integer
expansion, plus the bookkeeping needed to decode a solved bitstring back into
the user's original variables.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from itertools import count
from math import floor, log2
from typing import Dict, List, Optional

from .expr import Expr


@dataclass
class LogicalVarSpec:
    """Metadata for one user-facing variable, recording how it was encoded into
    raw qubits so that a solved bitstring can be decoded back."""
    kind: str                      # "binary" | "integer" | "categorical"
    name: str
    qubit_indices: List[int]
    weights: Optional[List[float]] = None   # for "integer": bit weights (incl. adjusted top bit)
    lo: Optional[int] = None
    hi: Optional[int] = None
    options: Optional[List] = None          # for "categorical"

    def decode(self, bit_values: Dict[int, int]):
        bits = [bit_values[i] for i in self.qubit_indices]
        if self.kind == "binary":
            return bits[0]
        if self.kind == "integer":
            return self.lo + sum(w * b for w, b in zip(self.weights, bits))
        if self.kind == "categorical":
            active = [opt for opt, b in zip(self.options, bits) if b == 1]
            if len(active) == 1:
                return active[0]
            if len(active) == 0:
                return None  # infeasible one-hot violation
            return tuple(active)  # infeasible: more than one selected
        raise ValueError(f"unknown kind {self.kind!r}")


class VariableRegistry:
    """Owns the flat pool of raw qubit indices for a Model and the list of
    LogicalVarSpec describing how user-facing variables map onto them."""

    def __init__(self):
        self._counter = count()
        self.qubit_names: Dict[int, str] = {}
        self.logical_vars: List[LogicalVarSpec] = []

    def new_qubit(self, name: str) -> int:
        idx = next(self._counter)
        self.qubit_names[idx] = name
        return idx

    @property
    def n_qubits(self) -> int:
        return len(self.qubit_names)

    # ---- encodings ------------------------------------------------------------
    def binary_var(self, name: str) -> Expr:
        idx = self.new_qubit(name)
        self.logical_vars.append(LogicalVarSpec("binary", name, [idx]))
        return Expr.var(idx)

    def integer_var(self, name: str, lo: int, hi: int) -> Expr:
        """Section 2.2's logarithmic integer expansion for X in [lo, hi]."""
        if hi < lo:
            raise ValueError(f"integer_var({name!r}): hi ({hi}) must be >= lo ({lo})")
        N = hi - lo
        if N == 0:
            # degenerate: fixed constant, no qubits needed
            self.logical_vars.append(LogicalVarSpec("integer", name, [], weights=[], lo=lo, hi=hi))
            return Expr.constant(lo)
        m = floor(log2(N))
        weights = [2 ** k for k in range(m)]
        weights.append(N - (2 ** m - 1))  # adjusted top bit, exact per Section 2.2
        idxs = [self.new_qubit(f"{name}__b{k}") for k in range(len(weights))]
        expr = Expr.constant(lo)
        for idx, w in zip(idxs, weights):
            expr = expr + w * Expr.var(idx)
        self.logical_vars.append(LogicalVarSpec("integer", name, idxs, weights=weights, lo=lo, hi=hi))
        return expr

    def categorical_var(self, name: str, options: list):
        """Section 2.1's one-hot categorical selector. Returns a dict mapping
        each option to its Expr (a single qubit). The caller (Model) is
        responsible for adding the implied sum-to-one constraint."""
        if len(options) < 2:
            raise ValueError("categorical_var needs at least 2 options")
        idxs = [self.new_qubit(f"{name}__{opt}") for opt in options]
        exprs = {opt: Expr.var(idx) for opt, idx in zip(options, idxs)}
        self.logical_vars.append(LogicalVarSpec("categorical", name, idxs, options=list(options)))
        return exprs

    def slack_var(self, name: str, hi: int) -> Expr:
        """A nonnegative integer slack in [0, hi], reusing the same log encoding
        (registered as kind='integer' with lo=0 so it decodes/reports normally)."""
        return self.integer_var(name, 0, hi)

    def decode_all(self, bit_values: Dict[int, int]) -> Dict[str, object]:
        return {spec.name: spec.decode(bit_values) for spec in self.logical_vars}
