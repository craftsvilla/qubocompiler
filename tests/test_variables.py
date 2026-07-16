import itertools
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qubocompiler.variables import VariableRegistry


def test_integer_var_reaches_every_value_in_range():
    for lo, hi in [(0, 3), (0, 7), (0, 8), (0, 20), (2, 9), (5, 5)]:
        reg = VariableRegistry()
        expr = reg.integer_var(f"x_{lo}_{hi}", lo, hi)
        spec = reg.logical_vars[-1]
        n = len(spec.qubit_indices)
        reached = set()
        for bits in itertools.product((0, 1), repeat=n) if n else [()]:
            assignment = dict(zip(spec.qubit_indices, bits))
            reached.add(int(round(expr.evaluate(assignment))))
        assert reached == set(range(lo, hi + 1)), (lo, hi, reached)


def test_integer_var_qubit_count_matches_log_bound():
    import math
    reg = VariableRegistry()
    reg.integer_var("x", 0, 23)
    spec = reg.logical_vars[-1]
    assert len(spec.qubit_indices) == math.floor(math.log2(23)) + 1


def test_categorical_var_one_hot_decode():
    reg = VariableRegistry()
    exprs = reg.categorical_var("choice", ["red", "green", "blue"])
    spec = reg.logical_vars[-1]
    for i, opt in enumerate(["red", "green", "blue"]):
        bits = [0, 0, 0]
        bits[i] = 1
        assignment = dict(zip(spec.qubit_indices, bits))
        assert spec.decode(assignment) == opt
        # cross-check via the returned Expr for that option evaluates to 1
        assert exprs[opt].evaluate(assignment) == 1
        for other in ["red", "green", "blue"]:
            if other != opt:
                assert exprs[other].evaluate(assignment) == 0


def test_binary_var():
    reg = VariableRegistry()
    e = reg.binary_var("b")
    assert e.evaluate({0: 0}) == 0
    assert e.evaluate({0: 1}) == 1
