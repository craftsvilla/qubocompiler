"""
A numpy-vectorized exhaustive QUBO solver used ONLY by the benchmark scripts
(not part of the core qubocompiler library, which stays dependency-free).
Lets both sides of a comparison be exact-solved up to ~22 qubits in seconds
instead of minutes, so the benchmark measures whether a penalty choice is
sound -- not how fast a pure-Python loop happens to be.
"""
import numpy as np


def fast_bruteforce(Q: dict, offset: float, n: int):
    """Q: {(i,j): coeff} with i<=j. Returns (best_bits: list[int], best_energy: float).

    Memory-conscious: never materializes an (N, n) matrix (which blows up
    memory for n>~20), only ever holds O(N) 1-D arrays -- one bit-column
    computed on demand per term, reused via a small cache.
    """
    N = 1 << n
    idx = np.arange(N, dtype=np.uint64)
    col_cache = {}

    def col(i):
        if i not in col_cache:
            col_cache[i] = ((idx >> np.uint64(i)) & 1).astype(np.float32)
        return col_cache[i]

    energy = np.full(N, float(offset), dtype=np.float32)
    for (i, j), c in Q.items():
        if i == j:
            energy += np.float32(c) * col(i)
        else:
            energy += np.float32(c) * col(i) * col(j)

    best = int(np.argmin(energy))
    best_bits = [(best >> k) & 1 for k in range(n)]
    return best_bits, float(energy[best])
