"""
End-to-end regression test: reproduces the exact worked example from
"Toward a General Theory of QUBO Modeling" Section 4 -- a 3-asset,
budget-constrained portfolio problem -- entirely through the Model API,
and checks the compiled QUBO's brute-force ground state against the paper's
independently-verified answer: X* = (2,1,1), cost exactly using the budget,
f(X*) = -55.4.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qubocompiler import Model


def test_portfolio_example_reproduces_paper_ground_state():
    Sigma = [
        [4.0, 1.0, 0.5],
        [1.0, 3.0, 0.8],
        [0.5, 0.8, 2.0],
    ]
    mu = [0.8, 0.5, 0.3]
    alpha = 35.0
    c = [2, 3, 1]
    B = 8

    m = Model("portfolio")
    X = [m.integer_var(f"X{i}", 0, 3) for i in range(3)]

    risk = sum(Sigma[i][j] * X[i] * X[j] for i in range(3) for j in range(3))
    ret = sum(mu[i] * X[i] for i in range(3))
    m.minimize(risk - alpha * ret)

    budget = sum(c[i] * X[i] for i in range(3))
    m.add_constraint(budget <= B, name="budget")

    qubo = m.compile(penalty_bound="auto")

    assert qubo.n_qubits <= 12  # 6 asset bits + up to 4 slack bits, no ancillas needed here

    assignment, energy, decoded = qubo.brute_force_optimum(max_qubits=16)

    X_star = tuple(decoded[f"X{i}"] for i in range(3))
    assert X_star == (2, 1, 1), X_star
    assert abs(energy - (-55.4)) < 1e-6, energy

    cost = sum(c[i] * X_star[i] for i in range(3))
    assert cost <= B


def test_penalty_report_is_populated_and_sound():
    m = Model("tiny")
    x = [m.integer_var(f"x{i}", 0, 3) for i in range(3)]
    m.minimize(sum(x[i] * x[i] for i in range(3)))
    m.add_constraint(sum(x) <= 5, name="cap")
    qubo = m.compile()
    report = qubo.penalty_report()
    assert len(report) == 1
    assert report[0].name == "cap"
    assert report[0].lam > report[0].bound_value  # strictly exceeds the proven threshold


def test_cardinality_constraint_with_binary_vars():
    """A small cardinality-constrained selection problem (as in the portfolio-
    optimization case study, Section 7.2): choose exactly K of n binary
    assets to minimize risk."""
    import random
    rnd = random.Random(1)
    n = 6
    K = 3
    m = Model("cardinality")
    x = [m.binary_var(f"a{i}") for i in range(n)]
    Q = [[rnd.uniform(-1, 1) if i != j else 0 for j in range(n)] for i in range(n)]
    obj = sum(Q[i][j] * x[i] * x[j] for i in range(n) for j in range(n) if i < j)
    m.minimize(obj)
    m.add_constraint(sum(x).eq(K), name="cardinality", penalty_bound="influence")

    qubo = m.compile()
    assignment, energy, decoded = qubo.brute_force_optimum(max_qubits=16)
    selected = sum(assignment[i] for i in range(n))
    assert selected == K


def test_ge_constraint_and_maximize():
    """A minimum-coverage style constraint (>=) combined with maximize()."""
    m = Model("coverage")
    x = [m.binary_var(f"x{i}") for i in range(4)]
    value = [3, 1, 4, 2]
    m.maximize(sum(value[i] * x[i] for i in range(4)))
    m.add_constraint(sum(x) >= 2, name="min_coverage")

    qubo = m.compile()
    assignment, energy, decoded = qubo.brute_force_optimum(max_qubits=16)
    n_selected = sum(assignment[i] for i in range(4))
    assert n_selected >= 2
    # maximize(v) was internally minimized as -v, so the true (maximized) value is -energy
    true_value = -energy
    # unconstrained-above optimum: including every positively-valued item is
    # always at least as good, so the true maximum is simply the full sum
    # (3+1+4+2=10), which trivially satisfies the >=2 coverage constraint.
    assert abs(true_value - 10) < 1e-6, true_value


def test_categorical_plus_integer_combo():
    """A small shipment-selection-flavored model: pick one option per 'gap'
    (categorical/one-hot) with an integer-encoded auxiliary count constraint."""
    m = Model("gaps")
    gap1 = m.categorical_var("gap1", ["seqA", "seqB", "seqC"])
    gap2 = m.categorical_var("gap2", ["seqA", "seqB", "seqC"])
    value = {"seqA": 5, "seqB": 2, "seqC": 8}
    m.maximize(sum(value[o] * gap1[o] for o in value) + sum(value[o] * gap2[o] for o in value))

    qubo = m.compile()
    assignment, energy, decoded = qubo.brute_force_optimum(max_qubits=16)
    assert decoded["gap1"] == "seqC"
    assert decoded["gap2"] == "seqC"
    assert abs(-energy - 16) < 1e-6, -energy
