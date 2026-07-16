"""
Topological translation to a physical Ising Hamiltonian (Section 5 of
"Toward a General Theory of QUBO Modeling"), via x_i = (1 - z_i) / 2.

    H_QUBO = sum_i Q_ii x_i + sum_{i<j} Q_ij x_i x_j + offset
    H_Ising = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j + offset'

with h_i = -1/2 (Q_ii + 1/2 sum_{j != i} Q_ij) and J_ij = 1/4 Q_ij, matching
the closed-form derivation verified in the paper.
"""
from __future__ import annotations
from typing import Dict, Tuple


def qubo_to_ising(Q: Dict[Tuple[int, int], float], offset: float):
    h: Dict[int, float] = {}
    J: Dict[Tuple[int, int], float] = {}
    new_offset = offset
    for (i, j), c in Q.items():
        if i == j:
            new_offset += c / 2.0
            h[i] = h.get(i, 0.0) - c / 2.0
        else:
            new_offset += c / 4.0
            h[i] = h.get(i, 0.0) - c / 4.0
            h[j] = h.get(j, 0.0) - c / 4.0
            key = (i, j) if i < j else (j, i)
            J[key] = J.get(key, 0.0) + c / 4.0
    return h, J, new_offset
