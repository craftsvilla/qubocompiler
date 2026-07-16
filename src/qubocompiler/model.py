"""
Model: the Pyomo/PuLP-style front end that ties together variable encodings
(Section 2), quadratization (Section 3), constraint-to-penalty conversion with
a proven bound (Section 4), and QUBO assembly, in one `.compile()` call.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple

from .expr import Expr, Constraint
from .variables import VariableRegistry
from .quadratize import quadratize
from .penalty_bounds import range_bound
from .ranges import expr_range
from .qubo import CompiledQUBO, PenaltyReport

_SAFETY_MARGIN = 1.0 + 1e-6  # theorem needs strict '>'; nudge just past the threshold


class Model:
    def __init__(self, name: str = "model"):
        self.name = name
        self.registry = VariableRegistry()
        self._objective: Expr = Expr.constant(0.0)
        self._sense = "min"
        self._constraints: List[Tuple[Constraint, str, Optional[str]]] = []
        self._auto_constraint_count = 0

    # ---- variables --------------------------------------------------------
    def binary_var(self, name: str) -> Expr:
        return self.registry.binary_var(name)

    def integer_var(self, name: str, lo: int, hi: int) -> Expr:
        return self.registry.integer_var(name, lo, hi)

    def categorical_var(self, name: str, options: list) -> Dict[object, Expr]:
        exprs = self.registry.categorical_var(name, options)
        total = Expr.constant(0.0)
        for e in exprs.values():
            total = total + e
        self.add_constraint(total.eq(1), name=f"{name}__one_hot")
        return exprs

    # ---- objective / constraints -------------------------------------------
    def minimize(self, expr: Expr):
        self._objective = expr
        self._sense = "min"

    def maximize(self, expr: Expr):
        self._objective = -expr
        self._sense = "max"

    def _objective_from_coeffs(
        self,
        variables: Dict[str, Expr],
        linear: Dict[str, float] = None,
        quadratic: Dict[Tuple[str, str], float] = None,
        offset: float = 0.0,
    ) -> Expr:
        """Bulk objective construction at name-keyed q_i / q_ij granularity --
        the same mental model as `minimize(50*x1 + ... + 15*x1*x2)`, but built
        directly from coefficient dicts (as you'd have from a returns vector
        and a covariance matrix) in O(terms) instead of O(terms^2). Use this
        once the objective has more than a few dozen pairwise terms; see
        Expr.from_index_coeffs for why the naive symbolic-sum form gets slow.
        """
        idx_of = {name: v.qubit_index() for name, v in variables.items()}
        lin_idx = {idx_of[name]: c for name, c in (linear or {}).items()}
        quad_idx = {
            tuple(sorted((idx_of[a], idx_of[b]))): c
            for (a, b), c in (quadratic or {}).items()
        }
        return Expr.from_index_coeffs(lin_idx, quad_idx, offset)

    def minimize_qubo(
        self,
        variables: Dict[str, Expr],
        linear: Dict[str, float] = None,
        quadratic: Dict[Tuple[str, str], float] = None,
        offset: float = 0.0,
    ):
        """minimize(): bulk form. `variables` maps your names to the Expr
        returned by binary_var (in insertion order or any order you like);
        `linear[name] = q_i`, `quadratic[(name_a, name_b)] = q_ij`."""
        self.minimize(self._objective_from_coeffs(variables, linear, quadratic, offset))

    def maximize_qubo(
        self,
        variables: Dict[str, Expr],
        linear: Dict[str, float] = None,
        quadratic: Dict[Tuple[str, str], float] = None,
        offset: float = 0.0,
    ):
        """maximize(): bulk form, see minimize_qubo."""
        self.maximize(self._objective_from_coeffs(variables, linear, quadratic, offset))

    def add_constraint(self, constraint: Constraint, name: Optional[str] = None,
                        penalty_bound: Optional[object] = None):
        """`penalty_bound` may be a mode string ('exact'/'l1'/'influence'/'auto')
        to override the model-level default for just this constraint, OR a
        literal number, in which case that exact value is used as lambda with
        no safety margin and no theorem-derived bound at all -- this mirrors
        manually picking a constant penalty weight (e.g. PyQUBO's Placeholder
        workflow, or D-Wave's cqm_to_bqm(lagrange_multiplier=...)), and exists
        primarily so this failure mode can be benchmarked honestly against the
        proven-bound modes rather than merely asserted to be worse."""
        if name is None:
            name = f"c{self._auto_constraint_count}"
            self._auto_constraint_count += 1
        self._constraints.append((constraint, name, penalty_bound))
        return name

    # ---- compilation --------------------------------------------------------
    def compile(
        self,
        penalty_bound: object = "auto",
        quad_penalty_scale: float = 3.0,
        brute_force_limit: int = 18,
    ) -> CompiledQUBO:
        """Run the full pipeline: quadratize the objective, then fold in each
        constraint's penalty (inequality -> exact slack -> equality, Section 2.2
        /4.3), each weighted by a value the Section 4 theorem proves sufficient.

        Every constraint's lambda -- and the quadratization scale used for any
        ancilla penalties -- is computed against a single FIXED reference: the
        range of the original, pre-quadratization objective alone. This is
        deliberate, not an approximation: since every constraint's penalty
        term and every ancilla's Rosenberg penalty is independently
        nonnegative and zero exactly when correct, the Section 4 theorem's
        domination argument goes through per-constraint against the bare
        objective's range -- it does NOT need to dominate the sum of
        everything added so far. Binding lambda to an ever-growing running
        total instead would still be correct, but compounds unnecessarily
        (each new constraint's bound multiplying up on top of the last one's),
        which is wasteful and distorts the energy landscape far more than
        needed for models with several constraints. See tests/test_multi_constraint.py
        for a regression test that would catch this regressing back to
        multiplicative growth.
        """
        pair_cache: Dict[frozenset, int] = {}

        obj_bound_value, _ = range_bound(self._objective, mode=penalty_bound, brute_force_limit=brute_force_limit)
        base_scale = max(obj_bound_value, _running_scale(self._objective), 1.0)

        f_quad, f_penalty, pair_cache = quadratize(
            self._objective, self.registry, quad_penalty_scale, running_scale=base_scale, pair_cache=pair_cache
        )
        running = f_quad + f_penalty
        reports: List[PenaltyReport] = []

        for constraint, cname, mode_override in self._constraints:
            residual_expr, relation = constraint.normalized()
            mode = mode_override or penalty_bound

            if relation == "<=":
                hi, lo = expr_range(residual_expr, brute_force_limit)
                s_max = max(0, int(round(-lo))) if lo < 0 else 0
                if s_max > 0:
                    slack = self.registry.slack_var(f"{cname}__slack", s_max)
                    residual = residual_expr + slack
                else:
                    residual = residual_expr
            elif relation == "==":
                residual = residual_expr
            else:
                raise ValueError(f"Unexpected normalized relation {relation!r}")

            sq = residual * residual
            sq_quad, sq_penalty, pair_cache = quadratize(
                sq, self.registry, quad_penalty_scale,
                running_scale=base_scale, pair_cache=pair_cache,
            )

            if isinstance(mode, (int, float)) and not isinstance(mode, bool):
                # literal manual lambda: no theorem, no safety margin, no bound
                # computation at all -- exactly mirrors picking a constant by hand.
                lam = float(mode)
                bound_value, mode_used = lam, "manual"
            else:
                # NOTE: bounded against the ORIGINAL objective (self._objective),
                # not the running total -- see the domination argument above.
                bound_value, mode_used = range_bound(self._objective, mode=mode, brute_force_limit=brute_force_limit)
                lam = max(bound_value, 0.0) * _SAFETY_MARGIN
                if lam == 0.0:
                    lam = 1.0  # degenerate case: objective is constant; any positive lambda works

            running = running + lam * sq_quad + sq_penalty
            reports.append(PenaltyReport(cname, relation, lam, mode_used, bound_value))

        Q, offset = _extract_qubo(running)
        return CompiledQUBO(Q, offset, self.registry, reports, sense=self._sense)


def _running_scale(expr: Expr) -> float:
    return sum(abs(c) for c in expr.terms.values()) + abs(expr.offset)


def _extract_qubo(expr: Expr) -> Tuple[Dict[Tuple[int, int], float], float]:
    if expr.degree() > 2:
        raise RuntimeError(
            "Internal error: expression still has degree > 2 after quadratization; "
            "this should not happen -- please file a bug report."
        )
    Q: Dict[Tuple[int, int], float] = {}
    for k, c in expr.terms.items():
        if len(k) == 0:
            continue
        elif len(k) == 1:
            (i,) = tuple(k)
            key = (i, i)
        else:
            i, j = sorted(k)
            key = (i, j)
        Q[key] = Q.get(key, 0.0) + c
    return Q, expr.offset
