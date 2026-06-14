"""The Quantum Fourier Transform, built from gates rather than the DFT matrix.

The QFT sends a basis state ``|j>`` to ``(1/sqrt(N)) sum_k omega^{jk} |k>`` with
``omega = e^{2 pi i / N}`` and ``N = 2^n``. The famous one-line proof is that
this output *factorizes* across qubits::

    QFT|j> = (1/sqrt(N)) tensor_l ( |0> + e^{2 pi i j / 2^{l+1}} |1> )

so each output qubit only needs a Hadamard (to create the superposition) and a
fan-in of controlled phase rotations (to dial in the lower bits of ``j``). The
construction below is exactly that, ending with the qubit-reversing swaps that
the factorization above implies. With ``qubits[0]`` the most-significant bit it
reproduces the analytic amplitudes ``omega^{jk}/sqrt(N)`` to machine precision.
"""

from __future__ import annotations

import numpy as np

from . import gates
from .statevector import Register


def qft(reg: Register, qubits=None, swap: bool = True) -> Register:
    """Apply the QFT to ``qubits`` of ``reg`` in place (``qubits[0]`` = MSB).

    ``qubits`` defaults to the whole register. Pass ``swap=False`` to skip the
    final bit-reversal (useful when the caller will undo it anyway).
    """
    if qubits is None:
        qubits = range(reg.n)
    qubits = list(qubits)
    n = len(qubits)

    for i in range(n):
        reg.apply(gates.H, [qubits[i]])
        # Rotate qubit i by the lower-order bits held on qubits i+1 .. n-1.
        for j in range(i + 1, n):
            angle = 2 * np.pi / 2 ** (j - i + 1)
            reg.apply(gates.cphase(angle), [qubits[j], qubits[i]])

    if swap:
        for i in range(n // 2):
            reg.apply(gates.SWAP, [qubits[i], qubits[n - 1 - i]])
    return reg


def iqft(reg: Register, qubits=None, swap: bool = True) -> Register:
    """Apply the inverse QFT to ``qubits`` of ``reg`` in place.

    It is ``qft`` run backwards: undo the swaps, then for each qubit undo its
    controlled rotations (negated angles) and its Hadamard, in reverse order.
    """
    if qubits is None:
        qubits = range(reg.n)
    qubits = list(qubits)
    n = len(qubits)

    if swap:
        for i in range(n // 2):
            reg.apply(gates.SWAP, [qubits[i], qubits[n - 1 - i]])

    for i in reversed(range(n)):
        for j in reversed(range(i + 1, n)):
            angle = -2 * np.pi / 2 ** (j - i + 1)
            reg.apply(gates.cphase(angle), [qubits[j], qubits[i]])
        reg.apply(gates.H, [qubits[i]])
    return reg
