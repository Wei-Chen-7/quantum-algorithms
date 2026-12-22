"""Plot Shor's order-finding readout: peaks at multiples of 2^t / r (matplotlib).

Run from the project root::

    python examples/shor_plot.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qsim import gates, shor  # noqa: E402
from qsim.qft import iqft  # noqa: E402
from qsim.statevector import Register  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def order_finding_readout(a, N, t):
    """Run the order-finding circuit and return the counting-register histogram."""
    m = (N - 1).bit_length()
    target = list(range(t, t + m))
    reg = Register(t + m)
    reg.apply(gates.X, [target[-1]])
    for q in range(t):
        reg.apply(gates.H, [q])
    for c in range(t):
        power = pow(a, 2 ** (t - 1 - c), N)
        reg.apply(gates.controlled(shor.modmul_unitary(power, N, m)), [c] + target)
    iqft(reg, range(t))
    return reg.probabilities().reshape(2**t, 2**m).sum(axis=1)


def main():
    cases = [(7, 15, 8), (2, 21, 8)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, (a, N, t) in zip(axes, cases, strict=True):
        probs = order_finding_readout(a, N, t)
        r = next(k for k in range(1, N) if pow(a, k, N) == 1)
        ax.bar(np.arange(2**t), probs, width=1.0, color="C0")
        # The peaks sit at x ~ s * 2^t / r for s = 0, 1, ..., r-1.
        for s in range(r):
            ax.axvline(s * 2**t / r, color="C3", ls="--", lw=1, alpha=0.7)
        ax.set_title(f"a = {a}, N = {N}: peaks at multiples of $2^{{{t}}}/{r}$")
        ax.set_xlabel(f"measured x  (0 .. {2**t - 1})")
        ax.set_ylabel("probability")
        ax.set_xlim(-0.5, 2**t - 0.5)
        ax.grid(alpha=0.3)

    fig.suptitle("Shor order finding: the readout peaks reveal the period r")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "shor_period_peaks.png")
    fig.savefig(out, dpi=130)
    print(f"Figure written to {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
