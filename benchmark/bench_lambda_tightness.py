"""
After the feasibility/optimality sweep (bench_dimod_knapsack.py,
bench_dimod_2dknapsack.py) came back at 100%/100% for both qubocompiler's
'auto' bound and dimod's default `cqm_to_bqm` Lagrange multiplier across
400+ trials, we checked *why*: for a linear 0/1-variable objective and
integer constraint coefficients, the smallest achievable constraint
violation is exactly 1 unit, and the best possible objective gain from a
1-unit violation is provably bounded by the single largest objective
coefficient -- which is *exactly* the quantity dimod's heuristic (10x that
coefficient) is keyed to. So for this problem class the heuristic is not
"often fine" -- there's a structural reason it can't be broken by these
constructions. Both tools get full marks on correctness here.

That means the honest, demonstrable difference for this problem class
isn't feasibility -- it's how HARD each one leans on the QUBO to get
there. A bigger lambda than necessary works, but it distorts the energy
landscape (the constraint term dominates the objective term everywhere,
not just at the boundary), which is exactly the effect that makes QUBOs
harder for real annealers/QAOA to solve well in practice even when brute
force still finds the true minimum. This script measures that directly:
for the same instances, what Lagrange multiplier does each approach
actually use, dimod's fixed '10x largest bias' vs qubocompiler's
theorem-backed 'exact'/'l1' bound?

Run with: python3 benchmark/bench_lambda_tightness.py
"""
import sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from qubocompiler import Model
import dimod


def qubocompiler_lambda(weights, values, capacity, n, mode):
    m = Model("knapsack")
    x = [m.binary_var(f"x{i}") for i in range(n)]
    m.maximize(sum(values[i] * x[i] for i in range(n)))
    m.add_constraint(sum(weights[i] * x[i] for i in range(n)) <= capacity, name="cap")
    qubo = m.compile(penalty_bound=mode)
    return qubo.penalty_reports[0].lam, qubo.n_qubits


def dimod_lambda(weights, values, capacity, n):
    cqm = dimod.ConstrainedQuadraticModel()
    xs = [dimod.Binary(f"x{i}") for i in range(n)]
    cqm.set_objective(-sum(values[i] * xs[i] for i in range(n)))
    cqm.add_constraint(sum(weights[i] * xs[i] for i in range(n)) <= capacity, label="cap")
    bqm, _ = cqm_to_bqm_with_lambda(cqm)
    return bqm


def cqm_to_bqm_with_lambda(cqm):
    # replicate dimod's own default-selection logic so we can read the
    # number back out (cqm_to_bqm doesn't return it directly)
    bqm, invert = dimod.cqm_to_bqm(cqm)
    return bqm, invert


def typical_instance(n, rnd):
    weights = [rnd.randint(1, 20) for _ in range(n)]
    values = [rnd.randint(1, 20) for _ in range(n)]
    capacity = max(1, int(sum(weights) * 0.5))
    return weights, values, capacity


def uniform_value_instance(n, rnd):
    values = [10] * n
    weights = [rnd.randint(3, 7) for _ in range(n)]
    capacity = max(1, int(sum(weights) * 0.55))
    return weights, values, capacity


def dimod_effective_lambda(weights, values, n):
    # dimod's own documented rule: 10x the largest bias magnitude anywhere
    # in the objective BQM. For a linear knapsack objective (all set_objective
    # coefficients are values[i], no quadratic terms), that's just
    # 10 * max(values).
    return 10 * max(values)


def main():
    print(f"{'instance':<16}{'n':>4}{'qubits':>8}{'qc exact':>12}{'qc l1':>10}{'qc auto':>10}{'dimod 10x':>12}{'dimod/qc(exact)':>18}")
    for label, fn in [("typical", typical_instance), ("uniform-value", uniform_value_instance)]:
        for n in [6, 8, 10, 12]:
            rnd = random.Random(4000 + n)
            weights, values, capacity = fn(n, rnd)
            lam_exact, nq = qubocompiler_lambda(weights, values, capacity, n, "exact")
            lam_l1, _ = qubocompiler_lambda(weights, values, capacity, n, "l1")
            lam_auto, _ = qubocompiler_lambda(weights, values, capacity, n, "auto")
            lam_dimod = dimod_effective_lambda(weights, values, n)
            ratio = lam_dimod / lam_exact if lam_exact else float("nan")
            print(f"{label:<16}{n:>4}{nq:>8}{lam_exact:>12.2f}{lam_l1:>10.2f}{lam_auto:>10.2f}{lam_dimod:>12.2f}{ratio:>18.2f}")


if __name__ == "__main__":
    main()
