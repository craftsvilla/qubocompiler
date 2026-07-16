# Benchmark results

All numbers below are from real, executed runs in this repo (`benchmark/*.py`),
not estimates. Every QUBO/BQM is solved to exact optimality with a
numpy-vectorized brute force (`fast_bruteforce.py`), so every result is
attributable purely to the penalty weight, not to solver imperfection.
pyqubo itself could not be installed in the sandbox this was built in (its
build fetches Eigen via a blocked git clone), so the PyQUBO comparison
emulates its documented manual-`Placeholder` workflow using qubocompiler's
own literal-lambda escape hatch, clearly labeled as such below.

## 1. Feasibility/optimality vs dimod's `cqm_to_bqm` default

`bench_dimod_knapsack.py` and `bench_dimod_2dknapsack.py`, ~400 trials
across 0/1 knapsack (single constraint, four instance families) and a
2-dimensional knapsack (two constraints on deliberately mismatched
coefficient scales):

| instance family | sizes tested | qubocompiler auto | dimod default |
|---|---|---|---|
| typical random knapsack | n=4..10 | 100% | 100% |
| uniform-value (adversarial) | n=8..12 | 100% | 100% |
| unit-weight cardinality | n=8..14 | 100% | 100% |
| tight uniform-value | n=8..12 | 100% | 100% |
| mismatched-scale 2D knapsack | n=4..6 | 100% | 100% |

**Both are perfect here.** We went in expecting to catch dimod's default
failing on an adversarial construction and didn't manage it -- and there's
a structural reason: dimod's default is `10 x (largest single coefficient
in the objective)`. For a linear 0/1 objective with integer constraint
coefficients, the smallest possible constraint violation is exactly 1
unit, and the largest objective gain obtainable from a 1-unit violation is
provably bounded by that same largest single coefficient. So for this
problem class, the heuristic is measuring exactly the quantity it needs to
dominate -- it isn't "usually fine," it's structurally hard to break with
these constructions. Sizes above ~14-18 total qubits couldn't be verified
in this sandbox (brute force becomes too slow / memory-heavy beyond that),
so this isn't a claim that it holds at every scale, only that it held
everywhere we could exactly check it.

## 2. Penalty tightness (`bench_lambda_tightness.py`)

Same instances, comparing the actual Lagrange multiplier each approach
uses:

| instance | n | qubits | qc `exact` | qc `l1` | qc `auto` | dimod `10x` | dimod / qc(exact) |
|---|---|---|---|---|---|---|---|
| typical | 6 | 12 | 62.0 | 62.0 | 62.0 | 160.0 | 2.58x |
| typical | 8 | 14 | 91.0 | 91.0 | 91.0 | 190.0 | 2.09x |
| typical | 10 | 16 | 101.0 | 101.0 | 101.0 | 200.0 | 1.98x |
| typical | 12 | 18 | 158.0 | 158.0 | 158.0 | 200.0 | 1.27x |
| uniform-value | 6 | 11 | 60.0 | 60.0 | 60.0 | 100.0 | 1.67x |
| uniform-value | 8 | 13 | 80.0 | 80.0 | 80.0 | 100.0 | 1.25x |
| uniform-value | 10 | 15 | 100.0 | 100.0 | 100.0 | 100.0 | **1.00x** |
| uniform-value | 12 | 17 | 120.0 | 120.0 | 120.0 | 100.0 | **0.83x** |

Two things stand out:

- At small n, dimod's fixed `10x` rule is 1.3-2.6x larger than the
  provably-sufficient bound -- extra penalty that buys nothing (both are
  already feasible) but does distort the energy landscape more than
  necessary, which matters for annealers/QAOA even when brute force still
  finds the true optimum regardless of scale.
- At n=12 (uniform-value), dimod's fixed `100` actually falls **below**
  qubocompiler's `exact` threshold of `120` -- i.e. below the level the
  Section 4 theorem proves is *required* for a correctness guarantee. It
  still got the right answer in all 30/30 sampled trials at that size
  (see table 1), but that's not a guarantee, it's this particular random
  sample not happening to hit the worst case. This is the concrete
  difference between the two approaches: qubocompiler's bound comes with
  a proof that covers every instance of a given shape; dimod's fixed
  constant does not, and this table shows it operating below its own
  correctness margin already at a size we could still exactly verify.

## 3. Manual/naive penalty guessing, PyQUBO-workflow emulation (`bench_naive_manual.py`)

PyQUBO's documented workflow is "pick a `Placeholder` value, solve, check
feasibility, adjust." Reproduced here with qubocompiler's own literal-lambda
`penalty_bound=<number>` (bypasses the theorem entirely, mirrors picking a
constant by hand), 30 trials per size on typical knapsack instances:

| n | trials | naive-max (`lambda=max(values)`, no safety margin) | naive-small (`lambda=1`) | auto |
|---|---|---|---|---|
| 6 | 30 | 30/30 | 20/30 (67%) | 30/30 |
| 8 | 30 | 30/30 | 22/30 (73%) | 30/30 |
| 10 | 30 | 30/30 | 24/30 (80%) | 30/30 |
| 12 | 17 | 17/17 | 10/17 (59%) | 17/17 |

An under-informed manual guess (`lambda=1`, plausible if someone assumes a
normalized objective without checking) fails 20-40% of the time. A better
manual guess (`lambda=max(values)`, no safety margin) happens to hold up
here for the same structural reason dimod's heuristic does -- but it was a
guess, arrived at with no proof it would generalize, versus `auto`, which
is accompanied by one.

## Honest summary

The demonstrable advantage on this problem class is not "qubocompiler gets
more correct answers" -- on 0/1 knapsack, a well-chosen heuristic (dimod's)
or a lucky manual guess can match it. The advantage is: (1) a proof that
holds for every instance of a given shape, not just the ones tested, (2)
measurably tighter penalties when using `exact`/`l1` modes, which matters
for real annealer/QAOA performance even when brute force papers over it,
and (3) at least one concrete instance (n=12 uniform-value) where dimod's
fixed default already sits below the level our own theorem proves is
required -- an early warning sign for what should be expected to fail
outright at larger scales, even though we could not directly verify that
here (verification requires exact solving, and this sandbox's brute-force
ceiling is ~18-20 qubits).
