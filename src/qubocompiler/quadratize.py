"""
Generalized quadratization (Section 3 of "Toward a General Theory of QUBO
Modeling"): reduce any degree-d>2 monomial to degree <=2 by repeated pairwise
ancilla substitution, using the Rosenberg reduction operator, with ancilla
*sharing* across monomials that reuse the same variable pair (a basic
compiler-level optimization noted in Section 3.2).

    R(x_i x_j) = y  such that minimizing the penalty
        lam * (x_i x_j - 2 x_i y - 2 x_j y + 3 y)
    forces y = x_i * x_j at the minimum (Section 3.1). Substituting y for the
    pair x_i x_j inside any monomial containing both reduces that monomial's
    degree by exactly one; repeating drives every monomial to degree <= 2.

Honesty note (see README / paper Section 6 discussion): choosing a single
universally *tight* penalty weight for an arbitrary HUBO is not a fully solved
problem in the literature (Boros-Hammer / Dattani's survey both rely on
structure-specific or heuristic bounds). This module uses a documented,
overridable heuristic default -- `quad_penalty_scale` -- rather than silently
guessing. For the common case this library is built to nail exactly --
a quadratic objective with linear equality/inequality constraints -- this
module is never invoked at all (see model.py), so the heuristic only matters
for genuinely higher-order (cubic+) objectives or constraints.
"""
from __future__ import annotations
from typing import Dict, FrozenSet, Tuple

from .expr import Expr
from .variables import VariableRegistry

DEFAULT_QUAD_SCALE = 3.0  # Section 3.1 found lambda_quad > 1 sufficient for a
                          # unit-coefficient cubic monomial with no ties;
                          # 3x gives comfortable margin without being explored
                          # as a free parameter by default.


def quadratize(
    expr: Expr,
    registry: VariableRegistry,
    quad_penalty_scale: float = DEFAULT_QUAD_SCALE,
    running_scale: float = 0.0,
    pair_cache: Dict[FrozenSet[int], int] = None,
) -> Tuple[Expr, Expr, Dict[FrozenSet[int], int]]:
    """Reduce `expr` to an equivalent (in the enforced-minimum sense) degree<=2
    expression.

    Returns (quadratic_expr, ancilla_penalty_expr, pair_cache):
      - quadratic_expr: `expr` with every degree>2 monomial rewritten in terms
        of ancilla qubits (degree <= 2 guaranteed).
      - ancilla_penalty_expr: the Rosenberg penalty terms that must be ADDED
        (already appropriately weighted) to force every ancilla to equal its
        intended product at the optimum.
      - pair_cache: the {frozenset({i,j}): ancilla_qubit_index} cache used/extended,
        so callers can reuse it across multiple expressions (e.g. objective and
        several constraints) to avoid introducing duplicate ancillas for the
        same pair.

    If expr is already degree <= 2, this is a no-op: ancilla_penalty_expr is the
    zero expression and pair_cache is returned unchanged.
    """
    if pair_cache is None:
        pair_cache = {}
    if expr.degree() <= 2:
        return expr.copy(), Expr.constant(0.0), pair_cache

    penalty = Expr.constant(0.0)

    def get_ancilla(i: int, j: int, local_scale: float) -> int:
        key = frozenset((i, j))
        if key in pair_cache:
            return pair_cache[key]
        y = registry.new_qubit(f"anc_{i}_{j}")
        pair_cache[key] = y
        lam = quad_penalty_scale * max(1.0, local_scale, running_scale)
        nonlocal penalty
        # Rosenberg penalty: lam*(x_i x_j - 2 x_i y - 2 x_j y + 3 y)
        penalty = penalty + lam * (
            Expr({frozenset((i, j)): 1.0})
            - 2 * Expr({frozenset((i, y)): 1.0})
            - 2 * Expr({frozenset((j, y)): 1.0})
            + 3 * Expr({frozenset((y,)): 1.0})
        )
        return y

    new_terms: Dict[FrozenSet[int], float] = {}
    for monomial, coeff in expr.terms.items():
        k = set(monomial)
        while len(k) > 2:
            i, j, *rest = sorted(k)
            y = get_ancilla(i, j, abs(coeff))
            k = {y} | set(rest)
        key = frozenset(k)
        new_terms[key] = new_terms.get(key, 0.0) + coeff

    quadratic_expr = Expr(new_terms, expr.offset)
    return quadratic_expr, penalty, pair_cache
