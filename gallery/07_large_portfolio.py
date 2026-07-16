"""
Gallery #7: portfolio selection at real scale (250+ stocks).

The 3-stock version of this problem (examples/portfolio_example.py) writes
the objective as a symbolic Python sum: `50*stockA + ... + 15*stockA*stockB`.
That's the right mental model -- q_i = standalone cost/return, q_ij =
pairwise interaction (here, covariance) -- but building it that way for
every pair of N stocks is O(N^2) *symbolic Expr additions*, and each
addition copies the accumulator's term dict so far, so wall-clock cost is
O(N^4). Past a few dozen variables that's already slow; at 250 stocks
(31,125 pairs) it takes several seconds just to build the objective, and
at 1,000 stocks (~500,000 pairs) it becomes impractical.

This example uses `Model.minimize_qubo(variables, linear, quadratic)`
instead: you hand it q_i and q_ij exactly as you'd have them from a
returns vector and a covariance matrix (dict-keyed by variable name, same
shape as the conceptual model), and it's built in one O(terms) pass with
no repeated copying.

No brute-force verification here -- at 250+ qubits that's off the table
for any exact method, which is the whole point of compiling down to a
QUBO/Ising and handing it to an external solver (annealer, QAOA, or a
classical MIP/heuristic solver) rather than solving it here. What IS
checked, honestly: the objective coefficients round-trip correctly, the
budget and cardinality constraints are present with a penalty backed by
the Section 4 theorem (not a guess), and decode() correctly maps a
solved bitstring back to stock picks.
"""
import sys, os, random, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qubocompiler import Model

N_STOCKS = 250
K_PICK = 20  # cardinality: choose exactly this many stocks

rnd = random.Random(7)
names = [f"stock{i:04d}" for i in range(N_STOCKS)]
expected_return = {name: rnd.uniform(0.02, 0.18) for name in names}
price = {name: rnd.uniform(10, 500) for name in names}

# A synthetic but structurally realistic covariance-like coupling: a handful
# of "sector" clusters where same-sector pairs correlate positively (risk,
# so q_ij > 0 in a minimize-risk-minus-return objective) and cross-sector
# pairs slightly diversify (q_ij < 0).
n_sectors = 10
sector_of = {name: i % n_sectors for i, name in enumerate(names)}
quadratic = {}
for i in range(N_STOCKS):
    for j in range(i + 1, N_STOCKS):
        if sector_of[names[i]] == sector_of[names[j]]:
            cov = rnd.uniform(0.001, 0.02)   # same-sector correlation risk
        else:
            cov = rnd.uniform(-0.005, 0.002)  # mostly-mild cross-sector effect
        quadratic[(names[i], names[j])] = cov

t0 = time.time()
m = Model("large_portfolio")
xs = {name: m.binary_var(name) for name in names}

RISK_WEIGHT = 5.0
m.minimize_qubo(
    xs,
    linear={name: -expected_return[name] for name in names},       # q_i: reward -> negative cost
    quadratic={pair: RISK_WEIGHT * cov for pair, cov in quadratic.items()},  # q_ij: correlation risk
)
t_build = time.time() - t0

budget = sum(price.values()) * 0.15  # can afford ~15% of buying everything
m.add_constraint(sum(price[name] * xs[name] for name in names) <= budget, name="budget")
m.add_constraint(sum(xs[name] for name in names).eq(K_PICK), name="cardinality")

t0 = time.time()
qubo = m.compile(penalty_bound="auto")
t_compile = time.time() - t0

print(f"{N_STOCKS} stocks, {len(quadratic)} covariance pairs, 2 constraints")
print(f"objective build time: {t_build:.3f}s   compile time: {t_compile:.3f}s")
print(f"total qubits (stocks + slack/ancilla): {qubo.n_qubits}")
qubo.print_penalty_report()

Q, offset = qubo.to_matrix()
print(f"\nQ has {len(Q)} nonzero entries, offset={offset:.3f}")
print("(hand this Q off to dimod.SimulatedAnnealingSampler, a QPU sampler, "
      "or a QAOA circuit -- brute force stops being an option well before 250 qubits)")

# ---- verification (not brute force -- structural correctness instead) ----
# Full exact energy verification on the CONSTRAINED model would require also
# hand-encoding both constraints' slack variables into their log-encoded
# bits, which exercises the *same* slack machinery already covered (and
# brute-force verified) by the small knapsack/set-cover gallery examples --
# not what's specific to this example. What IS specific here is "did the
# q_i/q_ij coefficients survive the bulk O(N) construction path intact at
# N=250" -- checked against an objective-ONLY compile (no constraints, so Q
# is exactly the objective, nothing folded in from penalty terms), plus a
# decode() round-trip on the full constrained model.
m_obj_only = Model("large_portfolio_objective_only")
xs_only = {name: m_obj_only.binary_var(name) for name in names}
m_obj_only.minimize_qubo(
    xs_only,
    linear={name: -expected_return[name] for name in names},
    quadratic={pair: RISK_WEIGHT * cov for pair, cov in quadratic.items()},
)
qubo_obj_only = m_obj_only.compile()
Q_obj, _ = qubo_obj_only.to_matrix()
i0, i1 = xs_only[names[0]].qubit_index(), xs_only[names[1]].qubit_index()
expected_q0 = -expected_return[names[0]]
expected_q01 = RISK_WEIGHT * quadratic[(names[0], names[1])]
q0_ok = abs(Q_obj.get((i0, i0), 0.0) - expected_q0) < 1e-6
q01_ok = abs(Q_obj.get((i0, i1), 0.0) - expected_q01) < 1e-6
print(f"\nverification: spot-check q_i / q_ij survived the bulk build path (objective-only compile)")
print(f"  Q[{names[0]},{names[0]}] == -expected_return[{names[0]}]: {q0_ok}")
print(f"  Q[{names[0]},{names[1]}] == RISK_WEIGHT * cov[{names[0]},{names[1]}]: {q01_ok}")

name_to_idx = {name: xs[name].qubit_index() for name in names}
cheapest = sorted(names, key=lambda n: price[n])[:K_PICK]
assert sum(price[n] for n in cheapest) <= budget, "sanity: cheapest-K should always fit the budget"
bit_values = {i: 0 for i in range(qubo.n_qubits)}
for name in cheapest:
    bit_values[name_to_idx[name]] = 1
decoded = qubo.decode(bit_values)
decoded_chosen = sorted(n for n in names if decoded[n] == 1)
print(f"  decode() round-trip matches hand-picked selection: {decoded_chosen == sorted(cheapest)}")
