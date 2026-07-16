"""
Demonstrates automatic quadratization of a higher-order (HUBO) objective term
-- Section 3's Rosenberg reduction with ancilla sharing -- reproducing the
cubic truth-table check from Section 3.1 of the paper, plus a degree-4 example
to show the recursive reduction and ancilla sharing across repeated pairs.

Run with:  python3 examples/hubo_quadratization_example.py
"""
import sys, os, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from qubocompiler.variables import VariableRegistry
from qubocompiler.quadratize import quadratize

reg = VariableRegistry()
x1 = reg.binary_var("x1")
x2 = reg.binary_var("x2")
x3 = reg.binary_var("x3")
x4 = reg.binary_var("x4")

cubic = x1 * x2 * x3
print(f"Objective: x1*x2*x3  (degree {cubic.degree()})")
quad, penalty, cache = quadratize(cubic, reg, quad_penalty_scale=3.0)
full = quad + penalty
print(f"Quadratized + penalty (degree {full.degree()}): introduced {len(cache)} ancilla(s)")

i1, i2, i3 = 0, 1, 2
(anc,) = [v for v in full.variables() if v not in (i1, i2, i3)]
print(f"\n{'x1':>3}{'x2':>3}{'x3':>3} | best y | min H | x1*x2*x3 (target)")
for a, b, c in itertools.product((0, 1), repeat=3):
    best = min(((full.evaluate({i1: a, i2: b, i3: c, anc: y}), y) for y in (0, 1)))
    print(f"{a:>3}{b:>3}{c:>3} | {best[1]:>6} | {best[0]:>5.2f} | {a*b*c}")

print("\n--- Ancilla sharing across a degree-4 objective with a repeated pair ---")
reg2 = VariableRegistry()
y1 = reg2.binary_var("y1")
y2 = reg2.binary_var("y2")
y3 = reg2.binary_var("y3")
y4 = reg2.binary_var("y4")
hubo = y1 * y2 * y3 * y4 + 2 * y1 * y2 * y3
print(f"Objective degree: {hubo.degree()}")
quad2, penalty2, cache2 = quadratize(hubo, reg2, quad_penalty_scale=3.0)
print(f"Quadratized degree: {(quad2 + penalty2).degree()}, ancillas used: {len(cache2)} "
      f"(pair (y1,y2) reused across both monomials)")
