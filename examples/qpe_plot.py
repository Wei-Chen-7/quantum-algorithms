"""Plot the quantum phase estimation readout histogram (needs matplotlib).

Run from the project root::

    python examples/qpe_plot.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qsim import algorithms, gates  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    t = 6
    N = 2**t
    cases = [(0.625, "phi = 5/8 (exact in 3 bits)"), (1 / 3, "phi = 1/3 (not representable)")]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, (phi, title) in zip(axes, cases, strict=True):
        phi_hat, probs = algorithms.phase_estimation(gates.phase(2 * np.pi * phi), [0, 1], t)
        xs = np.arange(N) / N
        ax.bar(xs, probs, width=1.0 / N, color="C0", align="center")
        ax.axvline(phi, color="C3", ls="--", lw=1.5, label=f"true phi = {phi:.4f}")
        ax.axvline(phi_hat, color="C2", ls=":", lw=1.5, label=f"estimate = {phi_hat:.4f}")
        ax.set_title(title)
        ax.set_xlabel(f"measured phase  x / 2^{t}")
        ax.set_xlim(0, 1)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("probability")
    fig.suptitle(f"Quantum phase estimation readout ({t} counting qubits)")
    fig.tight_layout()

    out = os.path.join(FIG_DIR, "qpe_histogram.png")
    fig.savefig(out, dpi=130)
    print(f"Figure written to {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
