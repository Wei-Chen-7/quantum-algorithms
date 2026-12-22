"""The simulator must apply gates correctly and stay normalized."""

import numpy as np
import pytest

from qsim import Register, gates


def test_initial_state_is_all_zeros():
    reg = Register(3)
    assert reg.prob_dict() == {"000": 1.0}


def test_x_flips_qubit():
    reg = Register(1)
    reg.apply(gates.X, [0])
    assert reg.prob_dict() == {"1": 1.0}


def test_x_on_middle_qubit_of_three():
    reg = Register(3)
    reg.apply(gates.X, [1])
    assert reg.prob_dict() == {"010": 1.0}


def test_hadamard_makes_superposition():
    reg = Register(1)
    reg.apply(gates.H, [0])
    probs = reg.probabilities()
    assert np.allclose(probs, [0.5, 0.5])


def test_bell_state():
    """H on q0 then CNOT(q0, q1) makes (|00> + |11>)/sqrt(2)."""
    reg = Register(2)
    reg.apply(gates.H, [0])
    reg.apply(gates.CNOT, [0, 1])
    pd = reg.prob_dict()
    assert set(pd) == {"00", "11"}
    assert np.isclose(pd["00"], 0.5) and np.isclose(pd["11"], 0.5)


def test_cnot_control_zero_is_identity():
    reg = Register(2)
    reg.apply(gates.X, [1])  # |01>
    reg.apply(gates.CNOT, [0, 1])  # control is 0 -> unchanged
    assert reg.prob_dict() == {"01": 1.0}


def test_norm_preserved_under_random_circuit():
    reg = Register(4, seed=0)
    rng = np.random.default_rng(1)
    for _ in range(50):
        q = int(rng.integers(4))
        reg.apply(gates.ry(float(rng.uniform(0, np.pi))), [q])
        c, t = rng.choice(4, size=2, replace=False)
        reg.apply(gates.CNOT, [int(c), int(t)])
    assert np.isclose(reg.norm(), 1.0)


def test_measurement_collapses_and_is_consistent():
    reg = Register(2)
    reg.apply(gates.H, [0])
    reg.apply(gates.CNOT, [0, 1])  # Bell state: outcomes must be correlated
    m0 = reg.measure(0)
    m1 = reg.measure(1)
    assert m0 == m1
    assert np.isclose(reg.norm(), 1.0)


def test_sampling_statistics():
    reg = Register(1, seed=42)
    reg.apply(gates.H, [0])
    counts = reg.sample(shots=4000)
    assert abs(counts["0"] - counts["1"]) < 400  # ~50/50 within noise


@pytest.mark.parametrize("seed", range(8))
def test_measure_all_collapses_to_the_outcome(seed):
    """Must hold even when gates have left the state tensor non-contiguous."""
    reg = Register(3, seed=seed)
    reg.apply(gates.H, [0]).apply(gates.H, [2]).apply(gates.CNOT, [2, 1])
    bits = reg.measure_all()
    assert reg.prob_dict() == {bits: 1.0}
    assert reg.measure_all() == bits


def test_phase_flip_rejects_wrong_length():
    with pytest.raises(ValueError):
        Register(3).phase_flip("1")


@pytest.mark.parametrize("qubits", [[0, 1], [1, 0], [2, 0], [1, 2]])
def test_diagonal_gate_matches_full_operator(qubits):
    """The diagonal shortcut agrees with multiplying by the 2^n phases directly."""
    diag = np.exp(1j * np.array([0.3, 1.1, -0.7, 2.0]))
    rng = np.random.default_rng(0)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    reg = Register(3)
    reg.state = psi.reshape(2, 2, 2).copy()
    reg.apply(np.diag(diag), qubits)
    bits = [format(x, "03b") for x in range(8)]
    expected = [psi[x] * diag[int(b[qubits[0]] + b[qubits[1]], 2)] for x, b in enumerate(bits)]
    assert np.allclose(reg.amplitudes(), expected, rtol=0, atol=1e-14)


def test_diagonal_gate_rejects_repeated_qubits():
    with pytest.raises(ValueError):
        Register(2).apply(gates.CZ, [0, 0])
