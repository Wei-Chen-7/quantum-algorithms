"""Quantum phase estimation: read the eigenphase of a gate off the counting
register, one bit of precision per qubit.

Run from the project root::

    python examples/qpe_demo.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import numpy as np  # noqa: E402

from qsim import algorithms, gates  # noqa: E402


def main():
    print("estimating the eigenphase of phase(2*pi*phi) on its |1> eigenstate")
    print("-" * 60)

    # Exactly representable phases: all the probability lands on one outcome.
    print("exact phases (phi = k / 2^t):")
    for phi, t in [(0.5, 3), (0.625, 3), (0.375, 4), (0.8125, 4)]:
        phi_hat, probs = algorithms.phase_estimation(gates.phase(2 * np.pi * phi), [0, 1], t)
        x = round(phi_hat * 2**t)
        print(f"  phi={phi:<7} t={t}: read |{x:0{t}b}> -> phi_hat={phi_hat:.4f}  (p={probs[x]:.3f})")

    # Irrational / non-representable phases land on the nearest 2^-t grid point.
    print("\ninexact phases (best t-bit estimate, with peak probability):")
    for phi, t in [(1 / 3, 8), (0.1, 10), (np.sqrt(2) - 1, 10)]:
        phi_hat, probs = algorithms.phase_estimation(gates.phase(2 * np.pi * phi), [0, 1], t)
        x = round(phi_hat * 2**t)
        print(
            f"  phi={phi:.5f} t={t}: phi_hat={phi_hat:.5f}  "
            f"(true {phi:.5f}, peak p={probs[x]:.3f})"
        )

    # The readout histogram for a non-representable phase: a sharp main peak
    # straddled by the usual phase-estimation skirt.
    print("\nreadout distribution for phi = 1/3, t = 5:")
    _, probs = algorithms.phase_estimation(gates.phase(2 * np.pi / 3), [0, 1], 5)
    for x in np.argsort(probs)[::-1][:5]:
        bar = "#" * int(40 * probs[x])
        print(f"  |{x:05b}> = {x:2d}/32 = {x / 32:.3f} | {bar} {probs[x]:.3f}")


if __name__ == "__main__":
    main()
