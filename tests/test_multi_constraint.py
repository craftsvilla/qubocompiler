"""
Regression test for the multi-constraint penalty-bound fix: adding several
constraints must NOT cause lambda to compound multiplicatively (which an
earlier version of model.py did, by re-bounding each constraint against the
ever-growing running total instead of the fixed original objective).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qubocompiler import Model


def test_many_constraints_do_not_compound_lambda():
    m = Model("set_cover_like")
    universe = list(range(6))
    subsets = [{0, 1, 2}, {2, 3}, {3, 4, 5}, {0, 4}, {1, 5}]
    x = [m.binary_var(f"s{i}") for i in range(len(subsets))]
    m.minimize(sum(x))
    for e in universe:
        coverers = [x[i] for i, s in enumerate(subsets) if e in s]
        m.add_constraint(sum(coverers) >= 1, name=f"cover_{e}")

    qubo = m.compile()
    lambdas = [r.lam for r in qubo.penalty_report()]
    assert len(lambdas) == 6
    # all six should be identical (bounded against the same fixed objective
    # range), not growing constraint-over-constraint
    assert max(lambdas) / min(lambdas) < 1.01, lambdas


def test_solution_still_correct_after_fix():
    import itertools
    m = Model("set_cover_like2")
    universe = list(range(6))
    subsets = [{0, 1, 2}, {2, 3}, {3, 4, 5}, {0, 4}, {1, 5}]

    def covers(selection):
        covered = set()
        for i, take in enumerate(selection):
            if take:
                covered |= subsets[i]
        return covered == set(universe)

    best_true = min(
        sum(combo)
        for combo in itertools.product((0, 1), repeat=len(subsets))
        if covers(combo)
    )

    x = [m.binary_var(f"s{i}") for i in range(len(subsets))]
    m.minimize(sum(x))
    for e in universe:
        coverers = [x[i] for i, s in enumerate(subsets) if e in s]
        m.add_constraint(sum(coverers) >= 1, name=f"cover_{e}")

    qubo = m.compile()
    assignment, energy, decoded = qubo.brute_force_optimum()
    chosen = [i for i in range(len(subsets)) if decoded[f"s{i}"] == 1]
    covered = set().union(*(subsets[i] for i in chosen)) if chosen else set()
    assert covered == set(universe)
    assert len(chosen) == best_true
