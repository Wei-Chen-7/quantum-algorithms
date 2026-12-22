"""Shor's algorithm must find true periods and factor 15 (and 21)."""

import numpy as np
import pytest

from qsim import shor


# --- building blocks -----------------------------------------------------

@pytest.mark.parametrize("a,N", [(2, 15), (7, 15), (4, 15), (2, 21), (5, 21), (8, 21)])
def test_modmul_unitary_is_unitary(a, N):
    U = shor.modmul_unitary(a, N)
    assert np.allclose(U.conj().T @ U, np.eye(U.shape[0]))


def test_modmul_unitary_permutes_residues():
    """Column x of M_a is the basis vector |a*x mod N|."""
    a, N = 2, 15
    U = shor.modmul_unitary(a, N)
    for x in range(N):
        assert U[:, x].argmax() == (a * x) % N


def test_convergents_of_simple_fraction():
    assert shor.convergents(1, 4) == [(0, 1), (1, 4)]
    # 5/8 = [0; 1, 1, 1, 1] -> convergents approach 5/8
    assert shor.convergents(5, 8)[-1] == (5, 8)


# --- order finding -------------------------------------------------------

def _true_order(a, N):
    return next(r for r in range(1, N) if pow(a, r, N) == 1)


@pytest.mark.parametrize("a", [2, 4, 7, 8, 11, 13])
def test_order_find_15(a):
    assert shor.order_find(a, 15) == _true_order(a, 15)


@pytest.mark.parametrize("a", [2, 5, 8, 10, 11, 13])
def test_order_find_21(a):
    # 13 qubits total (t=8 counting + 5 target) keeps this small.
    assert shor.order_find(a, 21, t=8) == _true_order(a, 21)


# --- factoring -----------------------------------------------------------

@pytest.mark.parametrize("a", [2, 4, 7, 8, 11, 13])
def test_shor_factors_15(a):
    factors = shor.shor(15, a)
    assert factors is not None
    p, q = factors
    assert p * q == 15
    assert {p, q} == {3, 5}


def test_shor_15_unlucky_base_returns_none():
    """a = 14 has order 2 but 14^1 == -1 (mod 15): no factors from this base."""
    assert shor.shor(15, 14) is None


@pytest.mark.parametrize("a", [2, 8, 10, 11, 13])
def test_shor_factors_21(a):
    factors = shor.shor(21, a, t=8)
    assert factors is not None
    p, q = factors
    assert p * q == 21
    assert {p, q} == {3, 7}


def test_shor_lucky_common_factor():
    """If a shares a factor with N, Shor returns it without any quantum work."""
    assert shor.shor(15, 6) == (3, 5)


def test_order_of_one_is_one():
    assert shor.order_find(1, 15) == 1


@pytest.mark.parametrize("N,a", [(15, 15), (15, 0), (7, 7), (2, 1)])
def test_shor_never_returns_trivial_factors(N, a):
    assert shor.shor(N, a) is None
