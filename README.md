# quantum-algorithms

A **quantum-circuit simulator written from scratch in NumPy**, plus clean
implementations of the canonical quantum algorithms built on top of it — up to
Shor's factoring. No Qiskit, no Cirq — the point is to show the linear algebra
underneath, not to call a library.

- **`qsim`** — an exact statevector simulator. Stores an `n`-qubit state as a
  rank-`n` tensor and applies gates by contraction in `O(2^n)`, so it never
  builds the full `2^n × 2^n` operator and Grover scales to ~12 qubits on a
  laptop.
- **Algorithms** — Grover search, teleportation, Deutsch–Jozsa, the quantum
  Fourier transform, phase estimation, Shor's period finding, and
  Bernstein–Vazirani, each written so the code reads like the circuit diagram.

![Grover amplification](figures/grover_amplification.png)

---

## Why this project

Quantum computing sits exactly on the physics/CS boundary I care about. Writing
the simulator myself — gate application via tensor contraction, projective
measurement with state collapse, the Born rule — forced me to understand how a
quantum computer actually evolves a state, rather than treating it as a black
box. The algorithms then exercise the interesting ideas: amplitude
amplification, entanglement as a resource, quantum parallelism, and — through
the Fourier transform and phase estimation — the period finding at the heart of
Shor's algorithm.

## What's inside

| Algorithm | Idea it demonstrates | Result |
|---|---|---|
| **Grover search** | amplitude amplification | finds 1 of `N` items in `~√N` queries |
| **Teleportation** | entanglement + classical communication | fidelity `1.000000`, no-cloning respected |
| **Deutsch–Jozsa** | quantum parallelism | constant-vs-balanced in **one** query |
| **Quantum Fourier transform** | the bridge to phase-based algorithms | matches `ωʲᵏ/√N`, inverts to machine precision |
| **Phase estimation** | reading an eigenphase into a register | recovers `φ` to `round(φ·2ᵗ)/2ᵗ` |
| **Shor (period finding)** | order finding via QPE + continued fractions | factors `15` and `21` |
| **Bernstein–Vazirani** | hidden linear structure | recovers an `n`-bit string in **one** query |

### Grover's search

Searching `N = 32` items for a marked state, the simulator amplifies it to near
certainty in 4 iterations — where classical brute force needs ~16 checks:

```
searching 32 = 2^5 items for |10110>
Grover iterations used: 4  (classical brute force needs ~16)
probability of measuring the marked state: 0.9992
top measurement outcomes (1000 shots):
  |10110>: 997
  |01011>: 1
  |00111>: 1
```

The figure above shows the success probability rising to ~1 at the optimal
`(π/4)√N` iterations and then *over-rotating* back down — the hallmark of
amplitude amplification.

### Quantum teleportation

An unknown qubit `0.6|0⟩ + 0.8i|1⟩` is moved from Alice to Bob across all four
Bell-measurement outcomes, each recovered with unit fidelity:

```
trial 0: Alice measured (1,0) -> Bob holds 0.600+0.000j|0> + 0.000+0.800j|1>   fidelity=1.000000
trial 1: Alice measured (1,1) -> Bob holds 0.600+0.000j|0> + 0.000+0.800j|1>   fidelity=1.000000
trial 2: Alice measured (0,0) -> Bob holds 0.600+0.000j|0> + 0.000+0.800j|1>   fidelity=1.000000
```

### Quantum Fourier transform & phase estimation

The QFT is built from gates, not from a hardcoded DFT matrix: a Hadamard and a
fan-in of controlled phase rotations per qubit, then the bit-reversing swaps.
It reproduces the analytic amplitudes `ωʲᵏ/√N` to machine precision and inverts
exactly. Phase estimation puts it to work — kick an eigenphase onto a counting
register and read it back, one bit of precision per qubit:

```
exact phases (phi = k / 2^t):
  phi=0.625   t=3: read |101> -> phi_hat=0.6250  (p=1.000)
inexact phases (best t-bit estimate, with peak probability):
  phi=0.33333 t=8: phi_hat=0.33203  (true 0.33333, peak p=0.684)
```

![Phase estimation readout](figures/qpe_histogram.png)

A representable phase puts all the probability on one outcome; a
non-representable one peaks at the nearest `2⁻ᵗ` grid point with the
characteristic phase-estimation skirt.

### Shor's algorithm

Factoring reduces to finding the period `r` of `x ↦ a·x mod N`, and *that* is
phase estimation on the modular-multiplication unitary (built here as an
explicit permutation, since `N` is small). The readout peaks at multiples of
`2ᵗ/r`; continued fractions turn a peak back into `r`, and `gcd` finishes the
job:

```
factoring N = 15
  a= 7: order r=4 (true 4) -> factors (3, 5)
factoring N = 21
  a= 2: order r=6 (true 6) -> factors (7, 3)

the only quantum step is finding the period; gcd does the rest:
  a=7, N=15: r=4, a^(r/2)=4
  gcd(4-1, 15) = 3,  gcd(4+1, 15) = 5
```

![Shor period peaks](figures/shor_period_peaks.png)

For `N = 15` every period is a power of two, so the peaks are exact; for
`N = 21` the order is `6`, so the continued-fraction step earns its keep
(13 qubits total). Some bases are unlucky — an odd order, or `a^{r/2} ≡ -1` —
and the code reports that and moves to the next `a`, exactly as the algorithm
prescribes.

### Bernstein–Vazirani

The companion to Deutsch–Jozsa: instead of a yes/no answer, it reads out a
hidden `n`-bit string `s` from `f(x) = s·x (mod 2)` in a single query, where
classically you would need `n`.

```
secret      1011  ->  measured      1011   [OK]  (1 query vs 4 classical)
secret  10110100  ->  measured  10110100   [OK]  (1 query vs 8 classical)
```

## Quickstart

```bash
pip install -r requirements.txt     # numpy + pytest
pip install matplotlib             # only for the *_plot.py scripts

python -m pytest -q                 # 132 tests: gates, simulator, algorithms
python examples/grover_demo.py
python examples/teleportation_demo.py
python examples/qpe_demo.py
python examples/shor_demo.py
python examples/bernstein_vazirani_demo.py
python examples/grover_plot.py       # regenerates the figures
python examples/qpe_plot.py
python examples/shor_plot.py
```

### Build your own circuit

```python
from qsim import Register, gates

reg = Register(2)            # |00>
reg.apply(gates.H, [0])      # superposition on qubit 0
reg.apply(gates.CNOT, [0, 1])  # entangle -> Bell state
print(reg.prob_dict())       # {'00': 0.5, '11': 0.5} up to rounding
print(reg.sample(shots=1000))  # measurement statistics
```

## How the simulator works

A state is a complex tensor of shape `(2,) * n`. Applying a `k`-qubit gate `U`
is a tensor contraction of `U`'s input legs with the targeted qubit axes:

```python
U = U.reshape([2]*k + [2]*k)                       # outputs | inputs
state = np.tensordot(U, state, axes=(inputs, qubits))
state = np.moveaxis(state, range(k), qubits)        # put axes back
```

Diagonal gates (`Z`, `S`, `T`, `CZ`, the QFT's controlled phases) skip the
contraction: they just rescale the affected slices of the state.

Measurement marginalizes `|amplitude|²` over the other qubits, samples an
outcome, projects out the inconsistent half, and renormalizes — the Born rule
plus wavefunction collapse, made explicit.

## Project layout

```
qsim/
  gates.py        # X, Y, Z, H, S, T, rotations, CNOT, CZ, SWAP, controlled(), cphase()
  statevector.py  # Register: apply / measure / sample
  algorithms.py   # grover, teleport, deutsch_jozsa, phase_estimation, bernstein_vazirani
  qft.py          # qft, iqft (Hadamards + controlled rotations + swaps)
  shor.py         # modmul_unitary, convergents, order_find, shor
examples/         # runnable demos (+ figures)
tests/            # 132 pytest checks
```

## References

- M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information*.
- L. K. Grover (1996), *A fast quantum mechanical algorithm for database search*.
- Bennett et al. (1993), *Teleporting an unknown quantum state*.
- P. W. Shor (1997), *Polynomial-time algorithms for prime factorization and
  discrete logarithms on a quantum computer*.
- A. Y. Kitaev (1995), *Quantum measurements and the Abelian stabilizer problem*
  (phase estimation).

## License

MIT — see [LICENSE](LICENSE).
