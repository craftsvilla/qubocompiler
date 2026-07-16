"""
Core polynomial expression system over binary (0/1) decision variables ("qubits").

An Expr represents a pseudo-Boolean polynomial:

    Expr = offset + sum_S coeff_S * prod_{i in S} q_i

where S ranges over arbitrary-size subsets of integer qubit indices (so Expr can
represent higher-order (HUBO) terms, not just quadratic ones -- quadratization
happens later, at compile time, in quadratize.py).

Because q_i in {0,1}, q_i**2 == q_i, so repeated indices in a monomial collapse
automatically -- this is implemented for free by using a Python frozenset of
indices as the term's key (set union of {i} with itself is just {i}).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, Tuple, Union

Number = (int, float)


def _as_expr(x) -> "Expr":
    if isinstance(x, Expr):
        return x
    if isinstance(x, Number):
        return Expr.constant(x)
    raise TypeError(f"Cannot combine Expr with object of type {type(x)!r}")


class Expr:
    """A pseudo-Boolean polynomial over integer-indexed binary variables."""

    __slots__ = ("terms", "offset")

    def __init__(self, terms: Dict[FrozenSet[int], float] = None, offset: float = 0.0):
        self.terms: Dict[FrozenSet[int], float] = dict(terms) if terms else {}
        self.offset: float = float(offset)

    # ---- construction helpers -------------------------------------------------
    @staticmethod
    def constant(c: float) -> "Expr":
        return Expr({}, float(c))

    @staticmethod
    def var(idx: int) -> "Expr":
        return Expr({frozenset((idx,)): 1.0}, 0.0)

    @staticmethod
    def from_index_coeffs(
        linear: Dict[int, float] = None,
        quadratic: Dict[Tuple[int, int], float] = None,
        offset: float = 0.0,
    ) -> "Expr":
        """Bulk-construct an Expr directly from qubit-index-keyed coefficient
        dicts: linear[i] = q_i, quadratic[(i, j)] = q_ij. This is an O(terms)
        single pass -- unlike building the same polynomial by summing many
        `coeff * x_i` / `coeff * x_i * x_j` Expr objects one at a time with
        Python's `+`, which is O(terms^2) because every `+` copies the
        accumulator's dict so far. For a few dozen variables that
        difference is invisible; for a few hundred (e.g. a 250-stock
        portfolio's ~31,000 pairwise covariance terms) the naive symbolic
        -sum approach takes single-digit seconds while this takes
        milliseconds, and at a few thousand variables the naive approach
        becomes impractical (quadratic blowup) while this stays linear in
        the number of terms supplied."""
        terms: Dict[FrozenSet[int], float] = {}
        for i, c in (linear or {}).items():
            if c == 0.0:
                continue
            k = frozenset((i,))
            terms[k] = terms.get(k, 0.0) + c
        for (i, j), c in (quadratic or {}).items():
            if c == 0.0:
                continue
            k = frozenset((i, j))
            terms[k] = terms.get(k, 0.0) + c
        return Expr(terms, offset)

    def copy(self) -> "Expr":
        return Expr(dict(self.terms), self.offset)

    def qubit_index(self) -> int:
        """For an Expr that is exactly one raw variable (as returned by
        `binary_var`/`Expr.var`, coefficient 1, no offset): return its qubit
        index. Used to translate a list of variables into the index-keyed
        coefficient dicts `from_index_coeffs` expects."""
        if self.offset != 0.0 or len(self.terms) != 1:
            raise ValueError("qubit_index(): expression is not a single raw variable")
        (k, v), = self.terms.items()
        if len(k) != 1 or v != 1.0:
            raise ValueError("qubit_index(): expression is not a single raw variable")
        (idx,) = tuple(k)
        return idx

    # ---- arithmetic -------------------------------------------------------
    def __add__(self, other) -> "Expr":
        other = _as_expr(other)
        out = self.copy()
        for k, v in other.terms.items():
            nv = out.terms.get(k, 0.0) + v
            if abs(nv) < 1e-15:
                out.terms.pop(k, None)
            else:
                out.terms[k] = nv
        out.offset += other.offset
        return out

    __radd__ = __add__

    def __neg__(self) -> "Expr":
        return Expr({k: -v for k, v in self.terms.items()}, -self.offset)

    def __sub__(self, other) -> "Expr":
        return self + (-_as_expr(other))

    def __rsub__(self, other) -> "Expr":
        return _as_expr(other) + (-self)

    def __mul__(self, other) -> "Expr":
        if isinstance(other, Number):
            return Expr({k: v * other for k, v in self.terms.items()}, self.offset * other)
        other = _as_expr(other)
        out_terms: Dict[FrozenSet[int], float] = {}

        def add_term(key, val):
            if val == 0.0:
                return
            nv = out_terms.get(key, 0.0) + val
            if abs(nv) < 1e-15:
                out_terms.pop(key, None)
            else:
                out_terms[key] = nv

        # cross terms self.terms x other.terms
        for k1, v1 in self.terms.items():
            for k2, v2 in other.terms.items():
                add_term(frozenset(k1 | k2), v1 * v2)
        # self.terms x other.offset
        for k1, v1 in self.terms.items():
            add_term(k1, v1 * other.offset)
        # self.offset x other.terms
        for k2, v2 in other.terms.items():
            add_term(k2, v2 * self.offset)
        new_offset = self.offset * other.offset
        return Expr(out_terms, new_offset)

    __rmul__ = __mul__

    def __pow__(self, p: int) -> "Expr":
        if not isinstance(p, int) or p < 0:
            raise ValueError("Expr power must be a non-negative int")
        result = Expr.constant(1.0)
        for _ in range(p):
            result = result * self
        return result

    def __truediv__(self, other) -> "Expr":
        if isinstance(other, Number):
            return self * (1.0 / other)
        raise TypeError("Expr can only be divided by a number")

    # ---- introspection ------------------------------------------------------
    def degree(self) -> int:
        return max((len(k) for k in self.terms), default=0)

    def variables(self):
        s = set()
        for k in self.terms:
            s |= k
        return s

    def evaluate(self, assignment: Dict[int, int]) -> float:
        """Evaluate this expression given a full {qubit_index: 0/1} assignment."""
        total = self.offset
        for k, v in self.terms.items():
            prod = v
            for i in k:
                prod *= assignment[i]
                if prod == 0:
                    break
            total += prod
        return total

    def is_quadratic_or_less(self) -> bool:
        return self.degree() <= 2

    # ---- constraint builders (Pyomo/PuLP-style) ------------------------------
    def __le__(self, other) -> "Constraint":
        return Constraint(self - _as_expr(other), "<=")

    def __ge__(self, other) -> "Constraint":
        return Constraint(self - _as_expr(other), ">=")

    def eq(self, other) -> "Constraint":
        return Constraint(self - _as_expr(other), "==")

    # NOTE: we deliberately do NOT overload __eq__/__hash__: Expr objects are not
    # meant to be hashed or compared for equality as Python objects, and keeping
    # default identity semantics avoids surprising bugs. Use `.eq(other)` to build
    # an equality constraint (`expr == value` is reserved for future convenience
    # sugar; see Model.add_constraint / Constraint for the explicit form).

    def __repr__(self):
        parts = []
        for k, v in sorted(self.terms.items(), key=lambda kv: (len(kv[0]), sorted(kv[0]))):
            names = "*".join(f"q{i}" for i in sorted(k)) if k else ""
            parts.append(f"{v:+g}{'*' if names else ''}{names}")
        if self.offset or not parts:
            parts.append(f"{self.offset:+g}")
        return " ".join(parts)


@dataclass
class Constraint:
    """A constraint of the form `expr <relation> 0`, e.g. built from `lhs <= rhs`
    via `(lhs - rhs) <= 0`, stored here as `expr` with `relation in {'==','<=','>='}`.
    """
    expr: Expr
    relation: str

    def normalized(self):
        """Return (residual_expr, relation) normalized to '==' or '<=' form
        (">=" is flipped to "<=" by negating the expression)."""
        if self.relation == ">=":
            return -self.expr, "<="
        return self.expr, self.relation
