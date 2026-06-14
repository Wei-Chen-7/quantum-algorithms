"""qsim -- a tiny exact statevector quantum-circuit simulator (NumPy only).

Build circuits on a :class:`~qsim.statevector.Register`, or call the prebuilt
algorithms: Grover search, teleportation, and Deutsch-Jozsa in
:mod:`qsim.algorithms`, the Fourier transform in :mod:`qsim.qft`, phase
estimation and Bernstein-Vazirani in :mod:`qsim.algorithms`, and Shor's
factoring in :mod:`qsim.shor`.
"""

from . import algorithms, gates, qft, shor
from .statevector import Register

__all__ = ["Register", "gates", "algorithms", "qft", "shor"]
__version__ = "0.2.0"
