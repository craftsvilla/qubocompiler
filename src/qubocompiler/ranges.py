"""
Range computation used to size slack variables (Section 2.2 applied to
inequality constraints, Section 4.3). For a LINEAR expression this is exact
and closed-form regardless of size (each term x_i contributes its coefficient
to the max if positive, else 0; the opposite for the min) -- this is the
common case for every constraint in the three case-study papers (Section 7).
For higher-degree expressions we fall back to the same exact/L1 machinery used
for penalty bounds.
"""
from __future__ import annotations
from .expr import Expr
from .penalty_bounds import exact_range, l1_range_bound, DEFAULT_BRUTE_FORCE_LIMIT


def linear_range(expr: Expr):
    """Exact (max, min) for a degree<=1 Expr, in closed form."""
    if expr.degree() > 1:
        raise ValueError("linear_range requires a degree<=1 expression")
    hi = expr.offset
    lo = expr.offset
    for k, c in expr.terms.items():
        if c > 0:
            hi += c
        else:
            lo += c
    return hi, lo


def expr_range(expr: Expr, brute_force_limit: int = DEFAULT_BRUTE_FORCE_LIMIT):
    """(max, min) of expr, exact for linear or small expressions, a safe L1
    over-estimate otherwise. Returns (max, min)."""
    if expr.degree() <= 1:
        return linear_range(expr)
    n = len(expr.variables())
    if n <= brute_force_limit:
        return exact_range(expr, brute_force_limit)
    return l1_range_bound(expr)
