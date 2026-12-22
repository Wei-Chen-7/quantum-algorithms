"""Shor's algorithm: factoring by quantum period finding.

To factor ``N``, pick ``a`` coprime to ``N`` and find the period ``r`` of
``f(x) = a^x mod N`` -- equivalently the multiplicative order of ``a``. If ``r``
is even and ``a^{r/2} != -1 (mod N)`` then ``gcd(a^{r/2} +/- 1, N)`` are
nontrivial factors. The only quantum part is finding ``r``; everything else
(continued fractions, gcd) is classical.

The order is found with phase estimation on the modular-multiplication unitary
``M_a : |x> -> |a*x mod N>``. ``M_a`` has eigenvalues ``e^{2 pi i s/r}``, so the
phase-estimation readout is ``approx s/r`` for a random ``s``; continued
fractions then recover ``r``. ``N`` is small enough here that ``M_a`` is built
explicitly as a permutation matrix -- the honest "we cheated on the hard part of
the engineering, not the algorithm" version.
"""

from __future__ import annotations

from math import gcd

import numpy as np

from . import gates
from .qft import iqft
from .statevector import Register


def modmul_unitary(a: int, N: int, m: int | None = None) -> np.ndarray:
    """Permutation matrix for ``|x> -> |(a*x) mod N>`` on ``m`` qubits.

    Values ``x >= N`` (the unused part of the ``2^m`` register) are left fixed so
    the map stays a bijection -- and hence unitary -- as long as ``gcd(a, N) = 1``.
    """
    if m is None:
        m = (N - 1).bit_length()
    dim = 2**m
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        U[((a * x) % N if x < N else x), x] = 1.0
    return U


def convergents(num: int, den: int):
    """Continued-fraction convergents ``p/q`` of the fraction ``num/den``.

    These are the best rational approximations to ``num/den`` with bounded
    denominator -- exactly what turns a noisy phase ``s/r`` back into ``r``.
    """
    cf = []
    a, b = num, den
    while b:
        cf.append(a // b)
        a, b = b, a % b

    out = []
    h_prev, h = 0, 1  # numerators   h_{-2}, h_{-1}
    k_prev, k = 1, 0  # denominators k_{-2}, k_{-1}
    for term in cf:
        h_prev, h = h, term * h + h_prev
        k_prev, k = k, term * k + k_prev
        out.append((h, k))
    return out


def order_find(a: int, N: int, t: int | None = None, m: int | None = None) -> int | None:
    """Quantum order finding: the least ``r > 0`` with ``a^r == 1 (mod N)``.

    Phase-estimate the eigenphases ``s/r`` of ``modmul_unitary(a, N)`` using ``t``
    counting qubits, then read the peaks of the resulting distribution and pass
    each through ``convergents`` to recover ``r``. Returns ``None`` if no peak
    yields a valid order. ``t`` defaults to ``2 * ceil(log2 N)`` counting qubits,
    enough precision for the continued fractions to pin down ``r``.
    """
    if m is None:
        m = (N - 1).bit_length()
    if t is None:
        t = 2 * m
    target = list(range(t, t + m))

    reg = Register(t + m)
    reg.apply(gates.X, [target[-1]])  # target register <- |1> (eigenstate mix of M_a)
    for q in range(t):
        reg.apply(gates.H, [q])
    # Controlled M_a^{2^p}: applying x -> a*x mod N that many times is just
    # multiplication by a^{2^p} mod N, so each power is one small permutation.
    for c in range(t):
        power = pow(a, 2 ** (t - 1 - c), N)
        reg.apply(gates.controlled(modmul_unitary(power, N, m)), [c] + target)
    iqft(reg, range(t))

    # Readout distribution over the counting register (marginalize the target).
    probs = reg.probabilities().reshape(2**t, 2**m).sum(axis=1)

    # Every measured peak s/r feeds the continued-fraction sieve. A valid
    # denominator q satisfies a^q == 1, so it is a multiple of the true order;
    # the smallest such q over all peaks is the order itself.
    orders = set()
    for x in np.nonzero(probs > 1e-9)[0]:
        # x = 0 reads as 0/1, i.e. q = 1, which only passes the check if a == 1.
        for _, q in convergents(int(x), 2**t):
            if 0 < q < N and pow(a, q, N) == 1:
                orders.add(q)
    return min(orders) if orders else None


def shor(N: int, a: int, t: int | None = None):
    """Factor ``N`` using base ``a`` via quantum order finding.

    Returns a pair of nontrivial factors ``(p, q)`` with ``p * q == N``, or
    ``None`` if this ``a`` is unlucky (odd order, ``a^{r/2} == -1``, or ``a`` a
    multiple of ``N``) and a different base should be tried, or if ``N = 2``,
    which has no nontrivial factors. Classically-easy cases are short-circuited:
    ``N`` even, or ``a`` already sharing a factor with ``N``.
    """
    if N % 2 == 0:
        return (2, N // 2) if N > 2 else None
    g = gcd(a, N)
    if g == N:  # a is a multiple of N: the common factor is N itself
        return None
    if g != 1:
        return (g, N // g)  # a accidentally shares a factor with N -- take it

    r = order_find(a, N, t=t)
    if r is None or r % 2 != 0:
        return None

    y = pow(a, r // 2, N)
    if y == N - 1:  # a^{r/2} == -1 (mod N): only the trivial factors come out
        return None

    for factor in (gcd(y - 1, N), gcd(y + 1, N)):
        if 1 < factor < N:
            return (factor, N // factor)
    return None
