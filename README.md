# qubocompiler

A small, dependency-free Python library that compiles constrained discrete optimization problems into QUBO / Ising Hamiltonians — automatically handling variable encoding, higher-order-term reduction, and constraint penalty weights, so you don't have to re-derive them by hand for every new problem.

It implements the pipeline from the paper *"Toward a General Theory of QUBO Modeling: Canonical Encodings, Exact Penalty Bounds, and Topological Translation"*:

1. **Encode** every variable onto the Boolean hypercube — one-hot categorical selectors and a logarithmic (binary) integer expansion, both with a minimal-qubit-count guarantee.
2. **Quadratize** any resulting term of degree > 2 automatically, via the Rosenberg reduction operator, sharing ancilla qubits across repeated variable pairs.
3. **Convert constraints to penalties** with a penalty weight computed from a *proven* sufficient bound — never a hand-tuned guess. Inequalities are converted to equalities via an exactly-sized slack variable.
4. **Translate** the resulting QUBO matrix to a physical Ising Hamiltonian (`h`, `J`, offset) in closed form.

This is a compiler, not a solver: it hands you a correct `Q` matrix / Ising Hamiltonian, and you run it on whatever you already use — a classical brute-force check for small models, simulated/quantum annealing, QAOA, or a QUBO-aware MIP solver.

## Why this exists

Most "QUBO for problem X" code re-derives the same three primitives from scratch every time: turning an integer into bits, turning an inequality into an equality, and picking a penalty weight "large enough to usually work." That last part is the most common source of silently wrong answers (penalty too small → an infeasible solution wins) or needlessly distorted energy landscapes (penalty too large → the true structure of the problem gets swamped). This library replaces the guesswork with the theorem: **if `λ > max f − min f`, the penalized Hamiltonian's global minimum provably lies in the feasible set and coincides with the true constrained optimum** — and computes that bound for you (exactly for small problems, via a safe, always-valid bound for large ones).

## Install

```bash
pip install -e .
# or, for dense-matrix export:
pip install -e ".[dense]"
```

No required dependencies. `numpy` is only needed for `qubo.to_dense()`.

## Quick start

```python
from qubocompiler import Model

m = Model("portfolio")

# integer_var auto-encodes X_i in {0,...,3} with the minimal number of qubits
X = [m.integer_var(f"X{i}", 0, 3) for i in range(3)]

Sigma = [[4.0, 1.0, 0.5], [1.0, 3.0, 0.8], [0.5, 0.8, 2.0]]
mu = [0.8, 0.5, 0.3]
alpha, c, B = 35.0, [2, 3, 1], 8

risk = sum(Sigma[i][j] * X[i] * X[j] for i in range(3) for j in range(3))
ret = sum(mu[i] * X[i] for i in range(3))
m.minimize(risk - alpha * ret)

m.add_constraint(sum(c[i] * X[i] for i in range(3)) <= B, name="budget")

qubo = m.compile()               # encoding + quadratization + penalty + assembly
qubo.print_penalty_report()      # -> [budget] <= 0  ->  lambda=61.3... (bound mode='exact', threshold=61.3)

Q, offset = qubo.to_matrix()     # {(i,j): coeff} dict form
h, J, ising_offset = qubo.to_ising()

# verification utility for small models (NOT a production solver):
assignment, energy, decoded = qubo.brute_force_optimum()
print(decoded)                   # {'X0': 2, 'X1': 1, 'X2': 1}
```

This exact example reproduces the paper's Section 4 worked result: `X* = (2,1,1)`, `f(X*) = -55.4`, budget used exactly `8`. See `examples/portfolio_example.py`.

## Variable encodings

| Call | Encoding | Qubits used |
|---|---|---|
| `m.binary_var(name)` | plain 0/1 | 1 |
| `m.integer_var(name, lo, hi)` | logarithmic (binary) expansion, Section 2.2 | `floor(log2(hi-lo)) + 1` |
| `m.categorical_var(name, options)` | one-hot selector, Section 2.1, auto-adds the sum-to-one constraint | `len(options)` |

Build objectives and constraints with ordinary Python arithmetic on the returned expressions (`+`, `-`, `*`, `sum(...)`, `<=`, `>=`, `.eq(...)`). Multiplying two encoded integers together is fine — the result stays representable and is only quadratized if it's genuinely higher than degree 2.

## Constraints and penalty bounds

```python
m.add_constraint(expr <= bound, name="c1")
m.add_constraint(expr >= bound, name="c2")
m.add_constraint(expr.eq(bound), name="c3")   # note: `.eq(...)`, not `==`
```

Each call to `model.compile(penalty_bound=...)` accepts:

- `"exact"` — brute-force the true `max f − min f` (only for small qubit counts; raises if the model is too big).
- `"l1"` — a cheap, always-valid interval bound: `sum(|positive coeffs|) + sum(|negative coeffs|)`. Works at any scale, can be loose.
- `"influence"` — `n * max_i I_i`, where `I_i` is the largest possible change in the objective from flipping a single bit. Proven in the paper (Section 7.2) to always bound `max f − min f`; often (not always) tighter than `l1` for large, sparse problems — this is the same family of bound used by large-scale cardinality-constrained portfolio-optimization papers.
- `"auto"` (default) — exact if the running total is small enough to brute-force, otherwise whichever of `l1` / `influence` is tighter.

You can override the mode per-constraint: `m.add_constraint(expr.eq(K), penalty_bound="influence")`.

`qubo.penalty_report()` returns, for every constraint, exactly which bound was computed and what `λ` was used — so the choice is always inspectable and reproducible, never a silent guess.

## Quadratization

If your objective or a constraint's left-hand side has degree > 2 (e.g. a genuine three-way interaction `x*y*z`), `model.compile()` automatically reduces it via the Rosenberg operator, introducing ancilla qubits `y_ij = x_i·x_j` and caching them so the *same* variable pair is never re-quadratized twice across the whole model.

**Honesty note:** picking a single, universally *tight* quadratization penalty weight for an arbitrary higher-order polynomial is not a fully solved problem in the literature (see Boros–Hammer, Dattani's survey). This library uses a documented, overridable default (`quad_penalty_scale`, default `3.0`, scaled against both the monomial's own coefficient and the running total's magnitude) rather than silently guessing — override it if your problem needs a tighter or looser margin. For the common case this library is built to handle exactly — quadratic objectives with linear equality/inequality constraints, which covers the great majority of real QUBO papers — this code path is never even invoked, since nothing is degree > 2 to begin with.

## What this library deliberately does *not* do (v1 scope)

No solvers are bundled — `qubo.to_matrix()` / `qubo.to_ising()` are meant to plug into whatever you already use (D-Wave Ocean/`dimod`, Qiskit optimization, a QUBO-aware MIP solver, your own simulated annealer). The one exception is `qubo.brute_force_optimum()`, a small exhaustive-search *verification* utility for small models (used throughout this project's own test suite) — it is not intended as a production solver and will refuse to run above `max_qubits` (default 20).

Known current limitations:
- Exact slack-based inequality handling assumes integer-valued coefficients (typical for combinatorial problems); pre-scale fractional costs to integers if needed.
- There's no built-in "all-different" / pairwise-inequality helper for log-encoded integers (e.g., job-shop-style no-two-jobs-same-slot constraints) — you can build these manually from the `Expr` primitives, but a convenience helper is a natural v2 addition.
- Quadratization's penalty weight is a documented heuristic (see above), not a proven-tight bound, for genuinely higher-order problems.

## Repository layout

```
src/qubocompiler/
  expr.py            Section 2/3 core: the pseudo-Boolean polynomial (Expr) and Constraint
  variables.py        Section 2: one-hot / log-integer encodings + decode()
  quadratize.py        Section 3: Rosenberg reduction with ancilla sharing
  penalty_bounds.py   Section 4: exact / L1 / influence bounds, proven sufficient
  ranges.py           closed-form linear range computation (for exact slack sizing)
  ising.py            Section 5: QUBO -> Ising closed-form translation
  qubo.py             CompiledQUBO result object: to_matrix / to_ising / decode / penalty_report
  model.py            the Model front end orchestrating the whole pipeline
tests/                 regression tests, including an end-to-end reproduction of
                       the paper's worked portfolio example's exact ground state
examples/              runnable scripts, including the same worked example
```

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## License

MIT — see `LICENSE`.
