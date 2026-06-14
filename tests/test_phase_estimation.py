"""Phase estimation must read back round(phi * 2^t) / 2^t."""

import numpy as np
import pytest

from qsim import algorithms, gates


@pytest.mark.parametrize(
    "phi,t",
    [
        (0.5, 1),     # 0.1
        (0.25, 2),    # 0.01
        (0.625, 3),   # 0.101  -- exactly representable
        (0.125, 3),
        (0.375, 4),
        (0.8125, 4),
    ],
)
def test_phase_estimation_exact_phases(phi, t):
    """A t-bit phase is recovered exactly, with all the probability on one peak."""
    U = gates.phase(2 * np.pi * phi)
    phi_hat, probs = algorithms.phase_estimation(U, eigenstate=[0, 1], t=t)
    assert phi_hat == pytest.approx(phi)
    assert probs[round(phi * 2**t)] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "phi,t",
    [(1 / 3, 8), (0.1, 10), (0.7, 6), (np.sqrt(2) - 1, 9)],
)
def test_phase_estimation_rounds_inexact_phases(phi, t):
    """A non-representable phase lands on the nearest t-bit grid point."""
    U = gates.phase(2 * np.pi * phi)
    phi_hat, _ = algorithms.phase_estimation(U, eigenstate=[0, 1], t=t)
    assert phi_hat == pytest.approx(round(phi * 2**t) / 2**t)


def test_phase_estimation_readout_distribution_is_normalized():
    phi_hat, probs = algorithms.phase_estimation(
        gates.phase(2 * np.pi / 3), eigenstate=[0, 1], t=7
    )
    assert probs.sum() == pytest.approx(1.0)
    assert phi_hat == pytest.approx(round((1 / 3) * 2**7) / 2**7)


def test_phase_estimation_on_s_gate():
    """The S gate is phase(pi/2); its |1> eigenphase is 1/4, exact in 2 bits."""
    phi_hat, _ = algorithms.phase_estimation(gates.S, eigenstate=[0, 1], t=2)
    assert phi_hat == pytest.approx(0.25)


def test_phase_estimation_trivial_eigenphase():
    """Eigenstate |0> of a phase gate has phase 0 regardless of the angle."""
    phi_hat, _ = algorithms.phase_estimation(
        gates.phase(2 * np.pi * 0.314), eigenstate=[1, 0], t=5
    )
    assert phi_hat == pytest.approx(0.0)
