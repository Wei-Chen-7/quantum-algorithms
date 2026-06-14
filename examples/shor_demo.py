"""Shor's algorithm: factor N by finding the period of x -> a*x mod N.

Run from the project root::

    python examples/shor_demo.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from math import gcd  # noqa: E402

from qsim import shor  # noqa: E402


def factor(N, bases, t=None):
    print(f"factoring N = {N}")
    print("-" * 56)
    for a in bases:
        r = shor.order_find(a, N, t=t)
        factors = shor.shor(N, a, t=t)
        true_r = next(k for k in range(1, N) if pow(a, k, N) == 1)
        note = ""
        if factors is None:
            note = "  (unlucky base: odd order or a^(r/2) = -1)"
        print(
            f"  a={a:2d}: order r={r} (true {true_r}) -> "
            f"factors {factors}{note}"
        )
    print()


def main():
    # N = 15: every period here is a power of two, so phase estimation is exact.
    factor(15, bases=[2, 4, 7, 8, 11, 13, 14])

    # N = 21: order 6 is not a power of two, so the continued-fraction step earns
    # its keep. 13 qubits total (t=8 counting + 5 target).
    factor(21, bases=[2, 5, 8, 10, 11, 13], t=8)

    print("the only quantum step is finding the period; gcd does the rest:")
    a, N = 7, 15
    r = shor.order_find(a, N)
    y = pow(a, r // 2, N)
    print(f"  a={a}, N={N}: r={r}, a^(r/2)={y}")
    print(f"  gcd({y}-1, {N}) = {gcd(y - 1, N)},  gcd({y}+1, {N}) = {gcd(y + 1, N)}")


if __name__ == "__main__":
    main()
