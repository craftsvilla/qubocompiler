import itertools
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qubocompiler.expr import Expr
from qubocompiler.variables import VariableRegistry
from qubocompiler.quadratize import quadratize


def test_cubic_reduction_matches_paper_truth_table():
    """Reproduces Section 3.1's truth-table verification: minimizing the
    quadratized form over the ancilla reproduces x1*x2*x3 exactly at every
    input, for a comfortably-large penalty scale."""
    reg = VariableRegistry()
    x1 = reg.binary_var("x1")
    x2 = reg.binary_var("x2")
    x3 = reg.binary_var("x3")
    cubic = x1 * x2 * x3
    assert cubic.degree() == 3

    quad, penalty, cache = quadratize(cubic, reg, quad_penalty_scale=3.0)
    full = quad + penalty
    assert full.degree() <= 2

    i1, i2, i3 = 0, 1, 2
    (anc_idx,) = [v for v in full.variables() if v not in (i1, i2, i3)]

    for x1v, x2v, x3v in itertools.product((0, 1), repeat=3):
        best = None
        for yv in (0, 1):
            assignment = {i1: x1v, i2: x2v, i3: x3v, anc_idx: yv}
            val = full.evaluate(assignment)
            if best is None or val < best:
                best = val
        assert abs(best - (x1v * x2v * x3v)) < 1e-9, (x1v, x2v, x3v, best)


def test_ancilla_sharing_reuses_pairs():
    reg = VariableRegistry()
    x1 = reg.binary_var("x1")
    x2 = reg.binary_var("x2")
    x3 = reg.binary_var("x3")
    x4 = reg.binary_var("x4")
    # two different cubic monomials sharing the pair (x1, x2)
    hubo = x1 * x2 * x3 + x1 * x2 * x4
    cache = {}
    quad, penalty, cache = quadratize(hubo, reg, quad_penalty_scale=3.0, pair_cache=cache)
    # only one ancilla should have been created for the shared (x1,x2) pair
    assert len(cache) == 1


def test_degree_le_2_is_a_no_op():
    reg = VariableRegistry()
    x1 = reg.binary_var("x1")
    x2 = reg.binary_var("x2")
    quad_expr = 3 * x1 * x2 + 2 * x1
    quad, penalty, cache = quadratize(quad_expr, reg, quad_penalty_scale=3.0)
    assert penalty.terms == {} and penalty.offset == 0.0
    assert cache == {}
    assert quad.terms == quad_expr.terms
