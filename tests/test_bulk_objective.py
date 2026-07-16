"""Regression tests for the bulk q_i/q_ij objective builder (Expr.from_index_coeffs,
Model.minimize_qubo/maximize_qubo), added to support large problems (hundreds to
thousands of variables) where writing the objective as a symbolic Python sum of
`coeff * x_i * x_j` terms is O(terms^2) and becomes impractically slow."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qubocompiler import Model
from qubocompiler.expr import Expr


def test_bulk_matches_symbolic_construction():
    m1 = Model("symbolic")
    a, b, c = m1.binary_var("a"), m1.binary_var("b"), m1.binary_var("c")
    obj_symbolic = 5 * a + 3 * b - 2 * c + 4 * a * b - 1.5 * b * c + 7.0

    m2 = Model("bulk")
    xs = {"a": m2.binary_var("a"), "b": m2.binary_var("b"), "c": m2.binary_var("c")}
    m2.minimize_qubo(
        xs,
        linear={"a": 5, "b": 3, "c": -2},
        quadratic={("a", "b"): 4, ("b", "c"): -1.5},
        offset=7.0,
    )

    for bits in [(0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 1, 1), (1, 0, 1)]:
        assignment1 = {0: bits[0], 1: bits[1], 2: bits[2]}
        assignment2 = {0: bits[0], 1: bits[1], 2: bits[2]}
        v1 = obj_symbolic.evaluate(assignment1)
        v2 = m2._objective.evaluate(assignment2)
        assert abs(v1 - v2) < 1e-9


def test_bulk_maximize_matches_manual_negation():
    m = Model("bulk_max")
    xs = {"a": m.binary_var("a"), "b": m.binary_var("b")}
    m.maximize_qubo(xs, linear={"a": 10, "b": 6}, quadratic={("a", "b"): -3})
    # maximize() stores -expr internally
    assert m._objective.evaluate({0: 1, 1: 1}) == -(10 + 6 - 3)
    assert m._objective.evaluate({0: 0, 1: 0}) == 0


def test_bulk_scales_to_hundreds_of_variables():
    n = 300
    m = Model("large")
    names = [f"x{i}" for i in range(n)]
    xs = {name: m.binary_var(name) for name in names}
    linear = {name: float(i % 7 - 3) for i, name in enumerate(names)}
    quadratic = {(names[i], names[i + 1]): 1.0 for i in range(n - 1)}  # a sparse chain, not all pairs
    m.minimize_qubo(xs, linear=linear, quadratic=quadratic)
    qubo = m.compile(penalty_bound="auto")
    assert qubo.n_qubits == n
    # spot-check one linear and one quadratic coefficient made it through intact
    Q, offset = qubo.to_matrix()
    assert Q.get((0, 0)) == linear["x0"]
    assert Q.get((0, 1)) == 1.0


def test_qubit_index_rejects_non_raw_variable():
    m = Model("m")
    a = m.binary_var("a")
    combo = 2 * a
    try:
        combo.qubit_index()
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_from_index_coeffs_matches_manual_sum_small_case():
    m = Model("m")
    a, b = m.binary_var("a"), m.binary_var("b")
    manual = 2 * a + 3 * b + 5 * a * b - 1.0
    bulk = Expr.from_index_coeffs(linear={0: 2, 1: 3}, quadratic={(0, 1): 5}, offset=-1.0)
    for bits in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        assignment = {0: bits[0], 1: bits[1]}
        assert abs(manual.evaluate(assignment) - bulk.evaluate(assignment)) < 1e-9
