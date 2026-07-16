import random
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qubocompiler.expr import Expr
from qubocompiler.penalty_bounds import exact_range, l1_range_bound, influence_bounds, range_bound


def _random_quadratic_expr(n, seed):
    rnd = random.Random(seed)
    terms = {}
    for i in range(n):
        terms[frozenset((i,))] = rnd.uniform(-3, 3)
        for j in range(i + 1, n):
            terms[frozenset((i, j))] = rnd.uniform(-2, 2)
    return Expr(terms, 0.0)


def test_influence_lemma_holds_on_random_instances():
    """Section 7.2's Lemma: max f - min f <= n * max_i I_i."""
    for seed in range(10):
        n = 10
        expr = _random_quadratic_expr(n, seed)
        fmax, fmin = exact_range(expr)
        actual_range = fmax - fmin
        I = influence_bounds(expr)
        bound = n * max(I.values())
        assert bound >= actual_range - 1e-9, (seed, actual_range, bound)


def test_l1_bound_holds():
    for seed in range(10):
        n = 8
        expr = _random_quadratic_expr(n, seed)
        fmax, fmin = exact_range(expr)
        hi, lo = l1_range_bound(expr)
        assert hi >= fmax - 1e-9
        assert lo <= fmin + 1e-9


def test_range_bound_auto_matches_exact_for_small_n():
    expr = _random_quadratic_expr(6, 0)
    bound_exact, mode = range_bound(expr, mode="auto", brute_force_limit=18)
    assert mode == "exact"
    fmax, fmin = exact_range(expr)
    assert abs(bound_exact - (fmax - fmin)) < 1e-9


def test_range_bound_auto_falls_back_for_large_n():
    expr = _random_quadratic_expr(20, 0)
    bound, mode = range_bound(expr, mode="auto", brute_force_limit=18)
    assert mode in ("l1", "influence")
    assert bound > 0
