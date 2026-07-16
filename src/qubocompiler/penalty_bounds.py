"""
Exact / safe penalty-bound computation (Section 4 of "Toward a General Theory
of QUBO Modeling").

Theorem (proven in the paper). If lambda > max_x f(x) - min_x f(x) over the
full Boolean domain, then the global minimizer of f(x) + lambda*g(x) -- where
g is a nonnegative integer-squared constraint residual, zero exactly on the
feasible set -- lies in the feasible set and coincides with the true
constrained optimum of f.

This module provides three ways to obtain a valid (sufficient) value for
`max_x f(x) - min_x f(x)`, all of which are proven-valid upper bounds, not
guesses:

  - "exact":     brute-force enumeration (only for small qubit counts).
  - "l1":        the interval/L1 bound  sum(positive coeffs) + sum(|negative coeffs|),
                 valid for any polynomial size, always a safe over-estimate.
  - "influence": n * max_i I_i, where I_i = sum of |coeff| over every monomial
                 touching variable i (the "single-bit influence"). Proven in
                 the paper's Section 7.2 Lemma: max f - min f <= n * max_i I_i.
                 Often (not always) tighter than the L1 bound, and is the
                 generalization of the bound used in real large-scale QUBO
                 papers (e.g. portfolio optimization with cardinality
                 constraints) for exactly this reason.
  - "auto":      exact if the expression is small enough to brute force,
                 otherwise min(l1, influence) -- i.e. always the tightest
                 *proven* bound available without solving the problem.
"""
from __future__ import annotations
import itertools
from typing import Dict

from .expr import Expr

DEFAULT_BRUTE_FORCE_LIMIT = 18  # 2**18 = 262,144 evaluations; fast in pure Python


def exact_range(expr: Expr, brute_force_limit: int = DEFAULT_BRUTE_FORCE_LIMIT):
    variables = sorted(expr.variables())
    n = len(variables)
    if n == 0:
        return expr.offset, expr.offset
    if n > brute_force_limit:
        raise ValueError(
            f"exact_range: {n} variables exceeds brute_force_limit={brute_force_limit}; "
            "use mode='l1', 'influence', or 'auto' instead."
        )
    fmax, fmin = None, None
    for bits in itertools.product((0, 1), repeat=n):
        assignment = dict(zip(variables, bits))
        val = expr.evaluate(assignment)
        if fmax is None or val > fmax:
            fmax = val
        if fmin is None or val < fmin:
            fmin = val
    return fmax, fmin


def l1_range_bound(expr: Expr):
    """Cheap, always-valid upper bound on (max - min): since every monomial's
    value ranges over [0, coeff] (if coeff>0) or [coeff, 0] (if coeff<0) as the
    binary variables vary independently, max(expr) <= offset + sum(positive
    coeffs) and min(expr) >= offset + sum(negative coeffs)."""
    pos = sum(c for c in expr.terms.values() if c > 0)
    neg = sum(c for c in expr.terms.values() if c < 0)  # negative number
    return pos + expr.offset, neg + expr.offset


def influence_bounds(expr: Expr) -> Dict[int, float]:
    """I_i = sum of |coeff| over every monomial containing variable i -- an
    upper bound on how much f can change from flipping a single bit i."""
    I: Dict[int, float] = {}
    for k, c in expr.terms.items():
        for i in k:
            I[i] = I.get(i, 0.0) + abs(c)
    return I


def range_bound(expr: Expr, mode: str = "auto", brute_force_limit: int = DEFAULT_BRUTE_FORCE_LIMIT):
    """Return (bound_value, mode_actually_used) where bound_value is a proven
    upper bound on max_x expr(x) - min_x expr(x)."""
    n = len(expr.variables())

    if mode == "exact":
        fmax, fmin = exact_range(expr, brute_force_limit)
        return fmax - fmin, "exact"

    if mode == "l1":
        hi, lo = l1_range_bound(expr)
        return hi - lo, "l1"

    if mode == "influence":
        I = influence_bounds(expr)
        m = max(I.values()) if I else 0.0
        return n * m, "influence"

    if mode == "auto":
        if n <= brute_force_limit:
            fmax, fmin = exact_range(expr, brute_force_limit)
            return fmax - fmin, "exact"
        hi, lo = l1_range_bound(expr)
        l1_val = hi - lo
        I = influence_bounds(expr)
        m = max(I.values()) if I else 0.0
        infl_val = n * m
        if infl_val <= l1_val:
            return infl_val, "influence"
        return l1_val, "l1"

    raise ValueError(f"Unknown penalty_bound mode {mode!r}: use 'exact', 'l1', 'influence', or 'auto'.")
