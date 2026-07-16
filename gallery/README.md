# Problem gallery

Seven classic combinatorial optimization problems, each modeled through the
*same* unmodified `qubocompiler.Model` API, each independently verified
against a ground truth computed without any QUBO involved (brute force on
the original problem, or a known feasibility fact). The point of this gallery
is breadth: nothing here is problem-specific in the library itself -- only
the model script changes.

| Script | Demonstrates |
|---|---|
| `01_knapsack.py` | `binary_var` + a single linear `<=` inequality (auto slack sizing) |
| `02_graph_coloring.py` | `categorical_var` (one-hot, auto sum-to-one) + a conflict term folded directly into the objective (no squaring needed) |
| `03_maxcut.py` | a purely unconstrained quadratic objective -- no constraints, no penalty terms at all |
| `04_set_cover.py` | several independent `>=` inequality constraints, and the multi-constraint lambda fix (all six get the same, non-compounding, penalty weight) |
| `05_bin_packing.py` | `categorical_var` combined with a linear per-bin `<=` capacity constraint |
| `06_tsp.py` | two interacting families of one-hot constraints (city-major and position-major) sharing one quadratic objective |
| `07_large_portfolio.py` | 250-stock portfolio via `Model.minimize_qubo` (bulk q_i/q_ij dicts), the O(N) construction path for problems too large for symbolic Python-sum objectives |

Run any of them directly:

```bash
python3 gallery/01_knapsack.py
```

Each script prints the qubit count, the penalty report (where applicable), the qubocompiler-derived solution, and the independently-computed ground truth, then asserts they match.
