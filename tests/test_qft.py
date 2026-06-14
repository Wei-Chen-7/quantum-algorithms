"""The QFT must reproduce the analytic DFT amplitudes and invert cleanly."""

import numpy as np
import pytest

from qsim import gates
from qsim.qft import iqft, qft
from qsim.statevector import Register


def _basis_register(n, j):
    """An n-qubit register prepared in the computational basis state |j>."""
    reg = Register(n)
    for q, bit in enumerate(format(j, f"0{n}b")):
        if bit == "1":
            reg.apply(gates.X, [q])
    return reg


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_qft_matches_analytic_amplitudes_all_basis_states(n):
    """For every |j>, QFT|j> has amplitudes omega^{jk}/sqrt(N)."""
    N = 2**n
    omega = np.exp(2j * np.pi / N)
    for j in range(N):
        reg = _basis_register(n, j)
        qft(reg)
        expected = np.array([omega ** (j * k) for k in range(N)]) / np.sqrt(N)
        assert np.allclose(reg.amplitudes(), expected)


@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_qft_matches_analytic_amplitudes_large(n):
    """Spot-check a few basis states up to 8 qubits (256 amplitudes)."""
    N = 2**n
    omega = np.exp(2j * np.pi / N)
    for j in [0, 1, 2, N // 3, N // 2, N - 1]:
        reg = _basis_register(n, j)
        qft(reg)
        expected = np.array([omega ** (j * k) for k in range(N)]) / np.sqrt(N)
        assert np.allclose(reg.amplitudes(), expected)


def test_qft_is_unitary_as_a_matrix():
    """Building the QFT column by column should give a unitary 2^n x 2^n matrix."""
    n = 3
    N = 2**n
    cols = []
    for j in range(N):
        reg = _basis_register(n, j)
        qft(reg)
        cols.append(reg.amplitudes())
    M = np.array(cols).T
    assert np.allclose(M.conj().T @ M, np.eye(N))


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7])
def test_qft_then_iqft_is_identity(n):
    """QFT followed by inverse QFT returns any input to machine precision."""
    rng = np.random.default_rng(n)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi /= np.linalg.norm(psi)

    reg = Register(n)
    reg.state = psi.reshape((2,) * n).copy()
    qft(reg)
    iqft(reg)
    assert np.allclose(reg.amplitudes(), psi)


def test_iqft_then_qft_is_identity():
    """The other order works too -- inverse first, then forward."""
    n = 4
    rng = np.random.default_rng(0)
    psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
    psi /= np.linalg.norm(psi)

    reg = Register(n)
    reg.state = psi.reshape((2,) * n).copy()
    iqft(reg)
    qft(reg)
    assert np.allclose(reg.amplitudes(), psi)


def test_qft_on_subset_of_qubits():
    """QFT can act on a chosen subset, leaving the others untouched."""
    reg = Register(3)
    reg.apply(gates.X, [2])  # |001>
    qft(reg, qubits=[0, 1])  # transform only the top two qubits
    iqft(reg, qubits=[0, 1])
    assert reg.prob_dict() == pytest.approx({"001": 1.0})
