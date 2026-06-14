"""Bernstein-Vazirani: recover a hidden n-bit string in a single oracle query.

Run from the project root::

    python examples/bernstein_vazirani_demo.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

from qsim import algorithms  # noqa: E402


def main():
    secrets = ["1011", "0000", "1111", "10110100", "1100101"]

    print("recovering a hidden bitstring s from f(x) = s . x (mod 2)")
    print("-" * 56)
    for s in secrets:
        recovered = algorithms.bernstein_vazirani(s, seed=0)
        ok = "OK" if recovered == s else "MISMATCH"
        print(f"  secret {s:>9}  ->  measured {recovered:>9}   [{ok}]  (1 query vs {len(s)} classical)")

    print("-" * 56)
    print("One evaluation of the oracle suffices; classically you would need")
    print("n queries, flipping one input bit at a time to read s off bit by bit.")


if __name__ == "__main__":
    main()
