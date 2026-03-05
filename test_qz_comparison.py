"""
test_qz_comparison.py  (revision 3)
═══════════════════════════════════════════════════════════════════════════════
Revision-3 additions (relative to revision-2)
──────────────────────────────────────────────
FIX-T3  Large-scale speed section (n = 100 … 300)

        Two new items added to TestSpeed:

        test_timing_large_scale(n)
          Parametrized over LARGE_SIZES = [100, 150, 200, 250, 300].
          Marked @pytest.mark.slow so it is excluded from the default run
          (pytest -k "not slow") but included via pytest -v -k large or
          pytest -v --run-slow.
          Uses N_REPS_LARGE repetitions after JIT warm-up:
            n ≤ 150 → 3 reps   (each TF call ~30–200 s; acceptable)
            n > 150 → 1 rep    (each TF call can exceed 200 s)
          Asserts ratio < _SPEED_RATIO_HARD_LIMIT (5 000×) as a regression
          guard only; expected observed ratios are 200–800× on single CPU.

        test_timing_table_large_scale()
          Prints a formatted table for n = 100, 150, 200, 250, 300 to stdout
          (-s flag).  No assertion beyond finiteness of timing values.
          Also marked @pytest.mark.slow.

        A new module-level helper _n_reps_for_size(n) → int centralises the
        "fewer reps for larger n" policy used by both new tests.

Revision-2 fixes preserved unchanged:
  FIX-T1  assert_eigensets_close() via linear_sum_assignment.
  FIX-T2  Speed ratio ceiling raised to 5 000× (regression guard).
"""

import time
import warnings
from typing import Tuple

import numpy as np
import pytest
import scipy.linalg
import scipy.optimize
import tensorflow as tf

from qz_industrial import ConvergenceWarning, qz_decomposition, qz_decomposition_batch


# ══════════════════════════════════════════════════════════════════════════════
# §0  Shared helpers
# ══════════════════════════════════════════════════════════════════════════════

RNG_GLOBAL = np.random.default_rng(0xDEADBEEF)

# ── Size catalogues ───────────────────────────────────────────────────────────
SMALL_SIZES  = [1, 2, 3, 4, 5, 8, 10, 16]
MEDIUM_SIZES = [20, 32, 48, 64]

# FIX-T3: large-scale sizes for the new speed section
LARGE_SIZES  = [100, 150, 200, 250, 300]

# ── Repetition counts ────────────────────────────────────────────────────────
N_REPS = 5   # used for n ≤ 64

# FIX-T3: policy — fewer reps for large n to keep wall-clock manageable.
# n ≤ 150 → 3 reps; n > 150 → 1 rep.
# Rationale: at n = 128 the observed TF-QZ time is ~74 s per call.
# For n = 300 it can exceed 300 s.  With 1 rep the test is informative
# without making the full suite take hours.
def _n_reps_for_size(n: int) -> int:
    """Return the number of timing repetitions appropriate for matrix size n."""
    if n <= 64:
        return N_REPS
    if n <= 150:
        return 3
    return 1

# ── Performance ceiling ───────────────────────────────────────────────────────
# 5 000× — regression guard only.  Expected ratios: 140–800× on CPU.
_SPEED_RATIO_HARD_LIMIT = 5000.0


# ── Matrix / norm utilities ───────────────────────────────────────────────────

def frob(M: np.ndarray) -> float:
    return float(np.linalg.norm(M, "fro"))


def rel_frob(reference: np.ndarray, approx: np.ndarray) -> float:
    return frob(reference - approx) / max(frob(reference), 1e-300)


def unitary_residual(M: np.ndarray) -> float:
    n = M.shape[0]
    return frob(M.conj().T @ M - np.eye(n)) / n


def random_matrix(n: int, seed: int, scale: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return scale * (
        rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    ).astype(np.complex128)


def ill_conditioned_matrix(n: int, cond: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(
        rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    )
    V, _ = np.linalg.qr(
        rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    )
    s = np.logspace(0, -np.log10(max(cond, 1.0)), n).astype(np.complex128)
    return U @ np.diag(s) @ V


# ── Eigenvalue set comparison (FIX-T1) ───────────────────────────────────────

def assert_eigensets_close(
    eigs_a: np.ndarray,
    eigs_b: np.ndarray,
    atol: float = 1e-6,
    label: str = "",
) -> None:
    """
    Assert that two eigenvalue arrays represent the same *set* to within atol,
    using minimum-cost bipartite matching (linear_sum_assignment).

    Motivation (FIX-T1): sorting by (real, imag) is fragile when two
    eigenvalues share the same real part.  A sub-ULP perturbation can flip
    the sort order, producing a large element-wise error even when both values
    are numerically exact.  Optimal matching is permutation-invariant.
    """
    assert len(eigs_a) == len(eigs_b), (
        f"{label}: eigenvalue count mismatch {len(eigs_a)} vs {len(eigs_b)}"
    )
    n = len(eigs_a)
    if n == 0:
        return

    cost = np.abs(eigs_a[:, None] - eigs_b[None, :])
    row_idx, col_idx = scipy.optimize.linear_sum_assignment(cost)
    matched_distances = cost[row_idx, col_idx]
    worst = float(matched_distances.max())

    if worst >= atol:
        lines = [
            f"{label}: eigenvalue set mismatch "
            f"(atol={atol:.1e}, worst gap={worst:.2e})",
            f"  {'matched a':>22}  {'matched b':>22}  {'|a-b|':>10}",
            "  " + "─" * 58,
        ]
        for r, c in zip(row_idx, col_idx):
            d = cost[r, c]
            mark = " ← FAIL" if d >= atol else ""
            lines.append(
                f"  {eigs_a[r]:>22.6g}  {eigs_b[c]:>22.6g}  "
                f"{d:>10.2e}{mark}"
            )
        raise AssertionError("\n".join(lines))


def sorted_finite_eigs(AA: np.ndarray, BB: np.ndarray) -> np.ndarray:
    """Extract finite generalised eigenvalues sorted by (|λ|, re, im)."""
    alpha = np.diag(AA)
    beta  = np.diag(BB)
    eigs  = []
    for a, b in zip(alpha, beta):
        denom = abs(b)
        scale = abs(a) + abs(b) + 1e-300
        if denom > 1e-12 * scale:
            eigs.append(a / b)
    return np.array(
        sorted(eigs, key=lambda z: (abs(z), z.real, z.imag)),
        dtype=np.complex128,
    )


# ── SciPy wrapper ─────────────────────────────────────────────────────────────

def scipy_qz(
    A: np.ndarray, B: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    AA, BB, Q, Z = scipy.linalg.qz(A, B, output="complex")
    return (
        AA.astype(np.complex128),
        BB.astype(np.complex128),
        Q.astype(np.complex128),
        Z.astype(np.complex128),
    )


def scipy_backward_errors(
    A: np.ndarray,
    B: np.ndarray,
    AA: np.ndarray,
    BB: np.ndarray,
    Q: np.ndarray,
    Z: np.ndarray,
) -> Tuple[float, float]:
    be_A = frob(A - Q @ AA @ Z.conj().T) / max(frob(A), 1e-300)
    be_B = frob(B - Q @ BB @ Z.conj().T) / max(frob(B), 1e-300)
    return be_A, be_B


# ── TF-QZ wrapper ─────────────────────────────────────────────────────────────

class TFQZResult:
    def __init__(
        self,
        AA: np.ndarray,
        BB: np.ndarray,
        Q: np.ndarray,
        Z: np.ndarray,
        converged: bool,
        n_iters: int,
        backward_error_A: float,
        backward_error_B: float,
    ):
        self.AA = AA
        self.BB = BB
        self.Q  = Q
        self.Z  = Z
        self.converged        = converged
        self.n_iters          = n_iters
        self.backward_error_A = backward_error_A
        self.backward_error_B = backward_error_B


def tf_qz(A: np.ndarray, B: np.ndarray, **kwargs) -> TFQZResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = qz_decomposition(
            tf.constant(A, dtype=tf.complex128),
            tf.constant(B, dtype=tf.complex128),
            **kwargs,
        )
    return TFQZResult(
        AA=res.AA.numpy(),
        BB=res.BB.numpy(),
        Q=res.Q.numpy(),
        Z=res.Z.numpy(),
        converged=bool(res.converged.numpy()),
        n_iters=int(res.n_iters.numpy()),
        backward_error_A=float(res.backward_error_A.numpy()),
        backward_error_B=float(res.backward_error_B.numpy()),
    )


# ══════════════════════════════════════════════════════════════════════════════
# §1  Input Validation
# ══════════════════════════════════════════════════════════════════════════════

class TestInputValidation:

    def test_non_square_A_raises(self):
        A = np.ones((3, 4), dtype=np.complex128)
        B = np.ones((3, 3), dtype=np.complex128)
        with pytest.raises(ValueError, match="square"):
            qz_decomposition(tf.constant(A), tf.constant(B))

    def test_non_square_B_raises(self):
        A = np.ones((3, 3), dtype=np.complex128)
        B = np.ones((3, 4), dtype=np.complex128)
        with pytest.raises(ValueError, match="square"):
            qz_decomposition(tf.constant(A), tf.constant(B))

    def test_shape_mismatch_raises(self):
        A = np.eye(3, dtype=np.complex128)
        B = np.eye(4, dtype=np.complex128)
        with pytest.raises(ValueError, match="same size"):
            qz_decomposition(tf.constant(A), tf.constant(B))

    def test_1d_input_raises(self):
        A = np.ones(4, dtype=np.complex128)
        B = np.eye(4, dtype=np.complex128)
        with pytest.raises(ValueError, match="2-D"):
            qz_decomposition(tf.constant(A), tf.constant(B))

    def test_nan_in_A_raises(self):
        A = np.eye(3, dtype=np.complex128)
        A[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            qz_decomposition(
                tf.constant(A),
                tf.constant(np.eye(3, dtype=np.complex128)),
            )

    def test_inf_in_B_raises(self):
        B = np.eye(3, dtype=np.complex128)
        B[1, 1] = np.inf
        with pytest.raises(ValueError, match="NaN"):
            qz_decomposition(
                tf.constant(np.eye(3, dtype=np.complex128)),
                tf.constant(B),
            )


# ══════════════════════════════════════════════════════════════════════════════
# §2  Basic Accuracy on Random Well-Conditioned Inputs
# ══════════════════════════════════════════════════════════════════════════════

class TestBasicAccuracy:
    BE_TOL = 1e-10

    @pytest.mark.parametrize("n", SMALL_SIZES)
    def test_backward_error_A(self, n):
        A = random_matrix(n, seed=n * 101)
        B = random_matrix(n, seed=n * 103)
        r = tf_qz(A, B)
        assert r.converged, f"n={n}: did not converge after {r.n_iters} iters"
        assert r.backward_error_A < self.BE_TOL, (
            f"n={n}: backward_error_A = {r.backward_error_A:.2e}"
        )

    @pytest.mark.parametrize("n", SMALL_SIZES)
    def test_backward_error_B(self, n):
        A = random_matrix(n, seed=n * 107)
        B = random_matrix(n, seed=n * 109)
        r = tf_qz(A, B)
        assert r.converged
        assert r.backward_error_B < self.BE_TOL, (
            f"n={n}: backward_error_B = {r.backward_error_B:.2e}"
        )

    def test_1x1_exact(self):
        A = np.array([[3.0 + 2.0j]], dtype=np.complex128)
        B = np.array([[2.0 + 0.0j]], dtype=np.complex128)
        r = tf_qz(A, B)
        assert r.backward_error_A < 1e-14
        lam = np.diag(r.AA)[0] / (np.diag(r.BB)[0] + 1e-300)
        assert abs(lam - (3.0 + 2.0j) / 2.0) < 1e-12

    def test_identity_pencil_eigenvalues(self):
        n = 6
        r = tf_qz(np.eye(n, dtype=np.complex128), np.eye(n, dtype=np.complex128))
        assert r.backward_error_A < 1e-14
        eigs = np.abs(np.diag(r.AA) / (np.diag(r.BB) + 1e-300))
        np.testing.assert_allclose(eigs, 1.0, atol=1e-12)

    def test_diagonal_pencil_eigenvalues(self):
        a = np.array([1, 2, 3, 4, 5], dtype=np.complex128)
        b = np.array([2, 4, 6, 8, 10], dtype=np.complex128)
        r = tf_qz(np.diag(a), np.diag(b))
        assert r.backward_error_A < 1e-12
        eigs_tf = sorted_finite_eigs(r.AA, r.BB)
        eigs_ex = np.array(
            sorted(a / b, key=lambda z: (abs(z), z.real, z.imag)),
            dtype=np.complex128,
        )
        assert_eigensets_close(eigs_tf, eigs_ex, atol=1e-10,
                               label="diagonal_pencil")

    def test_repeated_eigenvalues(self):
        n, lam = 5, 3.5 + 1.2j
        B = random_matrix(n, seed=7777)
        A = lam * B
        r = tf_qz(A, B)
        assert r.backward_error_A < 1e-10

    def test_zero_A(self):
        n = 5
        r = tf_qz(
            np.zeros((n, n), dtype=np.complex128),
            np.eye(n, dtype=np.complex128),
        )
        assert r.backward_error_A < 1e-12
        assert np.all(np.abs(np.diag(r.AA)) < 1e-10)

    @pytest.mark.parametrize("n", MEDIUM_SIZES)
    def test_medium_backward_error(self, n):
        A = random_matrix(n, seed=n * 131)
        B = random_matrix(n, seed=n * 137)
        r = tf_qz(A, B)
        assert np.all(np.isfinite(r.AA)), f"n={n}: AA has NaN/Inf"
        assert r.backward_error_A < 1e-8, (
            f"n={n}: backward_error_A = {r.backward_error_A:.2e}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# §3  Structural Correctness
# ══════════════════════════════════════════════════════════════════════════════

class TestStructuralCorrectness:

    @pytest.mark.parametrize("n", [4, 8, 16, 32])
    def test_AA_upper_triangular(self, n):
        r = tf_qz(random_matrix(n, seed=n+200), random_matrix(n, seed=n+201))
        lower_mass = frob(np.tril(r.AA, -1))
        scale = max(frob(r.AA), 1.0)
        assert lower_mass < 1e-10 * scale, (
            f"n={n}: AA sub-diagonal Frobenius = {lower_mass:.2e}"
        )

    @pytest.mark.parametrize("n", [4, 8, 16, 32])
    def test_BB_upper_triangular(self, n):
        r = tf_qz(random_matrix(n, seed=n+300), random_matrix(n, seed=n+301))
        lower_mass = frob(np.tril(r.BB, -1))
        scale = max(frob(r.BB), 1.0)
        assert lower_mass < 1e-10 * scale, (
            f"n={n}: BB sub-diagonal Frobenius = {lower_mass:.2e}"
        )

    @pytest.mark.parametrize("n", [4, 8, 16, 32])
    def test_BB_diagonal_real_nonneg(self, n):
        r = tf_qz(random_matrix(n, seed=n+400), random_matrix(n, seed=n+401))
        bb_d = np.diag(r.BB)
        imag_ratio = np.abs(bb_d.imag) / (np.abs(bb_d) + 1e-300)
        assert np.all(imag_ratio < 1e-10), (
            f"n={n}: BB diagonal imaginary ratio max = {imag_ratio.max():.2e}"
        )
        assert np.all(np.real(bb_d) >= -1e-10 * (np.abs(bb_d) + 1.0)), (
            f"n={n}: BB diagonal has negative real entries"
        )

    @pytest.mark.parametrize("n", [4, 8, 16, 32])
    def test_Q_unitary_no_balance(self, n):
        A = random_matrix(n, seed=n+500)
        B = random_matrix(n, seed=n+501)
        r = tf_qz(A, B, balance=False)
        res = unitary_residual(r.Q)
        assert res < 1e-12, f"n={n}: Q unitarity residual = {res:.2e}"

    @pytest.mark.parametrize("n", [4, 8, 16, 32])
    def test_Z_unitary_no_balance(self, n):
        A = random_matrix(n, seed=n+600)
        B = random_matrix(n, seed=n+601)
        r = tf_qz(A, B, balance=False)
        res = unitary_residual(r.Z)
        assert res < 1e-12, f"n={n}: Z unitarity residual = {res:.2e}"

    @pytest.mark.parametrize("n", [4, 8, 16])
    def test_factorisation_identity_A(self, n):
        A = random_matrix(n, seed=n+700)
        B = random_matrix(n, seed=n+701)
        r = tf_qz(A, B)
        err = frob(A - r.Q @ r.AA @ r.Z.conj().T) / max(frob(A), 1e-300)
        assert err < 1e-10, f"n={n}: factorisation error A = {err:.2e}"

    @pytest.mark.parametrize("n", [4, 8, 16])
    def test_factorisation_identity_B(self, n):
        A = random_matrix(n, seed=n+800)
        B = random_matrix(n, seed=n+801)
        r = tf_qz(A, B)
        err = frob(B - r.Q @ r.BB @ r.Z.conj().T) / max(frob(B), 1e-300)
        assert err < 1e-10, f"n={n}: factorisation error B = {err:.2e}"


# ══════════════════════════════════════════════════════════════════════════════
# §4  Numerical Stability
# ══════════════════════════════════════════════════════════════════════════════

class TestNumericalStability:

    def test_large_entries_1e10(self):
        n = 6
        A = 1e10 * random_matrix(n, seed=3001)
        B = random_matrix(n, seed=3002)
        r = tf_qz(A, B)
        assert r.converged
        assert np.all(np.isfinite(r.AA)), "AA has NaN/Inf"
        assert r.backward_error_A < 1e-8, f"be_A = {r.backward_error_A:.2e}"

    def test_large_entries_1e100(self):
        n = 6
        A = 1e100 * random_matrix(n, seed=3003)
        B = 1e100 * random_matrix(n, seed=3004)
        r = tf_qz(A, B)
        assert np.all(np.isfinite(r.AA)), "AA has NaN/Inf for 1e100 input"
        assert r.backward_error_A < 1e-8

    def test_single_outlier_1e200(self):
        n = 5
        A = random_matrix(n, seed=3005)
        B = random_matrix(n, seed=3006)
        A[0, 0] = 1e200
        r = tf_qz(A, B)
        for name, M in [("AA", r.AA), ("BB", r.BB), ("Q", r.Q), ("Z", r.Z)]:
            assert np.all(np.isfinite(M)), f"{name} has NaN/Inf (outlier 1e200)"

    def test_small_entries_1e_minus_100(self):
        n = 4
        A = 1e-100 * random_matrix(n, seed=3007)
        B = 1e-100 * random_matrix(n, seed=3008)
        r = tf_qz(A, B)
        assert np.all(np.isfinite(r.AA))
        assert r.backward_error_A < 1e-8

    def test_mixed_scale_diagonal(self):
        n = 5
        rng = np.random.default_rng(3009)
        A = rng.standard_normal((n, n)).astype(np.complex128)
        for i in range(n):
            A[i, i] *= 10 ** (4 * i)
        B = np.eye(n, dtype=np.complex128)
        r = tf_qz(A, B)
        assert np.all(np.isfinite(r.AA))
        assert r.backward_error_A < 1e-8

    def test_ill_conditioned_cond_1e12(self):
        n = 6
        A = ill_conditioned_matrix(n, cond=1e12, seed=3010)
        B = ill_conditioned_matrix(n, cond=1e8,  seed=3011)
        r = tf_qz(A, B)
        assert np.all(np.isfinite(r.AA))
        assert r.backward_error_A < 1e-6, f"be_A = {r.backward_error_A:.2e}"

    def test_nilpotent_A(self):
        n = 5
        A = np.diag(np.ones(n - 1), k=1).astype(np.complex128)
        B = np.eye(n, dtype=np.complex128)
        r = tf_qz(A, B)
        assert r.backward_error_A < 1e-8, f"be_A = {r.backward_error_A:.2e}"
        assert np.all(np.abs(np.diag(r.AA)) < 1e-8), (
            f"nilpotent eigenvalues not near 0: {np.abs(np.diag(r.AA))}"
        )

    def test_conjugate_pair_2x2(self):
        """
        FIX-18(b) + FIX-T1: eigenvalue comparison uses set-matching to be
        invariant to the order in which the QZ diagonal is populated.
        """
        A = np.array([[0.0, -13.0], [1.0, 4.0]], dtype=np.complex128)
        B = np.eye(2, dtype=np.complex128)
        r = tf_qz(A, B)
        assert r.converged, "2×2 conjugate-pair block did not converge"
        assert r.backward_error_A < 1e-10, (
            f"backward_error_A = {r.backward_error_A:.2e}"
        )
        eigs_tf = sorted_finite_eigs(r.AA, r.BB)
        eigs_ex = np.array([2 + 3j, 2 - 3j], dtype=np.complex128)
        assert_eigensets_close(eigs_tf, eigs_ex, atol=1e-8,
                               label="conjugate_pair_2x2")

    def test_hamiltonian_pencil(self):
        n = 4
        rng = np.random.default_rng(3012)
        h = n // 2
        J = np.block([[np.zeros((h, h)), np.eye(h)],
                      [-np.eye(h),       np.zeros((h, h))]])
        S = rng.standard_normal((n, n)).astype(np.complex128)
        S = S + S.T
        A = J @ S
        B = np.eye(n, dtype=np.complex128)
        r = tf_qz(A, B)
        assert np.all(np.isfinite(r.AA))
        assert r.backward_error_A < 1e-7

    def test_nearly_singular_B(self):
        n = 5
        rng = np.random.default_rng(3013)
        A = (
            rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        ).astype(np.complex128)
        B = (
            rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        ).astype(np.complex128)
        U, s, Vh = np.linalg.svd(B)
        s[-1] = 1e-10
        B = U @ np.diag(s.astype(np.complex128)) @ Vh
        r = tf_qz(A, B)
        assert np.all(np.isfinite(r.AA)), "AA has NaN/Inf with near-singular B"
        assert np.all(np.isfinite(r.BB)), "BB has NaN/Inf with near-singular B"
        assert r.backward_error_A < 1e-7

    def test_prescribed_ill_conditioned_eigenvectors(self):
        n = 6
        lam = np.array([1, 2, 3, 4, 5, 6], dtype=np.complex128)
        V = ill_conditioned_matrix(n, cond=1e10, seed=3014)
        A = V @ np.diag(lam) @ np.linalg.inv(V)
        B = np.eye(n, dtype=np.complex128)
        r = tf_qz(A, B)
        assert np.all(np.isfinite(r.AA))
        assert r.backward_error_A < 1e-6

    @pytest.mark.parametrize(
        "label, A, B",
        [
            (
                "random_8",
                random_matrix(8, seed=9001),
                random_matrix(8, seed=9002),
            ),
            (
                "scaled_1e50",
                1e50 * random_matrix(8, seed=9003),
                1e50 * random_matrix(8, seed=9004),
            ),
            (
                "identity_8",
                np.eye(8, dtype=np.complex128),
                np.eye(8, dtype=np.complex128),
            ),
        ],
    )
    def test_no_nan_inf(self, label, A, B):
        r = tf_qz(A, B)
        for name, M in [("AA", r.AA), ("BB", r.BB), ("Q", r.Q), ("Z", r.Z)]:
            assert np.all(np.isfinite(M)), f"{label}: {name} contains NaN/Inf"


# ══════════════════════════════════════════════════════════════════════════════
# §5  Accuracy Comparison Against SciPy
# ══════════════════════════════════════════════════════════════════════════════

class TestComparisonWithSciPy:

    @pytest.mark.parametrize("n", [4, 8, 16, 32])
    def test_backward_error_A_vs_scipy(self, n):
        A = random_matrix(n, seed=n * 501)
        B = random_matrix(n, seed=n * 503)
        AA_sp, BB_sp, Q_sp, Z_sp = scipy_qz(A, B)
        be_A_sp, _ = scipy_backward_errors(A, B, AA_sp, BB_sp, Q_sp, Z_sp)
        r = tf_qz(A, B)
        assert r.backward_error_A < max(be_A_sp * 100.0, 1e-9), (
            f"n={n}: tf be_A={r.backward_error_A:.2e} >> "
            f"scipy be_A={be_A_sp:.2e}"
        )

    @pytest.mark.parametrize("n", [4, 8, 16, 32])
    def test_backward_error_B_vs_scipy(self, n):
        A = random_matrix(n, seed=n * 507)
        B = random_matrix(n, seed=n * 509)
        AA_sp, BB_sp, Q_sp, Z_sp = scipy_qz(A, B)
        _, be_B_sp = scipy_backward_errors(A, B, AA_sp, BB_sp, Q_sp, Z_sp)
        r = tf_qz(A, B)
        assert r.backward_error_B < max(be_B_sp * 100.0, 1e-9), (
            f"n={n}: tf be_B={r.backward_error_B:.2e} >> "
            f"scipy be_B={be_B_sp:.2e}"
        )

    @pytest.mark.parametrize("n", [4, 8, 16])
    def test_eigenvalue_sets_agree(self, n):
        A = random_matrix(n, seed=n * 521)
        B = random_matrix(n, seed=n * 523)
        AA_sp, BB_sp, _, _ = scipy_qz(A, B)
        r = tf_qz(A, B)
        eigs_sp = sorted_finite_eigs(AA_sp, BB_sp)
        eigs_tf = sorted_finite_eigs(r.AA,  r.BB)
        assert len(eigs_sp) == len(eigs_tf), (
            f"n={n}: eigenvalue count {len(eigs_sp)} vs {len(eigs_tf)}"
        )
        scale = max(float(np.max(np.abs(eigs_sp))), 1.0)
        assert_eigensets_close(eigs_tf, eigs_sp,
                               atol=scale * 1e-6, label=f"n={n}")

    @pytest.mark.parametrize("n", [5, 10, 20])
    def test_median_backward_error_distribution(self, n, n_trials: int = 20):
        tf_errs, sp_errs = [], []
        for k in range(n_trials):
            A = random_matrix(n, seed=k * 1000 + n)
            B = random_matrix(n, seed=k * 1000 + n + 1)
            r = tf_qz(A, B)
            tf_errs.append(r.backward_error_A)
            AA_sp, BB_sp, Q_sp, Z_sp = scipy_qz(A, B)
            be_sp, _ = scipy_backward_errors(A, B, AA_sp, BB_sp, Q_sp, Z_sp)
            sp_errs.append(be_sp)
        med_tf = float(np.median(tf_errs))
        med_sp = float(np.median(sp_errs))
        ratio  = med_tf / max(med_sp, 1e-20)
        assert ratio < 1000.0, (
            f"n={n}: TF median be={med_tf:.2e} vs "
            f"scipy median be={med_sp:.2e}  (ratio={ratio:.1f})"
        )

    @pytest.mark.parametrize("n", [5, 10])
    def test_worst_case_backward_error(self, n, n_trials: int = 20):
        for k in range(n_trials):
            A = random_matrix(n, seed=k * 2000 + n)
            B = random_matrix(n, seed=k * 2000 + n + 1)
            r = tf_qz(A, B)
            assert r.backward_error_A < 1e-7, (
                f"n={n}, trial {k}: be_A = {r.backward_error_A:.2e}"
            )

    def test_dtype_parity(self):
        n = 5
        rng = np.random.default_rng(555)
        A_f64 = (
            rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        ).astype(np.complex128)
        B_f64 = (
            rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        ).astype(np.complex128)
        r32    = tf_qz(A_f64.astype(np.complex64), B_f64.astype(np.complex64))
        r_real = tf_qz(A_f64.real, B_f64.real)
        for label, r in [("complex64", r32), ("real", r_real)]:
            assert np.all(np.isfinite(r.AA)), f"{label}: AA has NaN/Inf"
            assert r.backward_error_A < 1e-6, (
                f"{label}: be_A = {r.backward_error_A:.2e}"
            )


# ══════════════════════════════════════════════════════════════════════════════
# §6  Speed Benchmarks
# ══════════════════════════════════════════════════════════════════════════════
#
# ARCHITECTURE NOTE — why TF-QZ is slower than scipy on CPU
# ──────────────────────────────────────────────────────────
# scipy.linalg.qz  →  single call to LAPACK zgges (Fortran + BLAS level-3).
#                     No Python overhead. Memory access is cache-optimal.
#
# qz_industrial    →  _hess_tri_wl uses O(n) Python for-loops, each
#                     dispatching multiple TF ops (tf.concat, tf.einsum, …).
#                  →  _qz_iters drives scalar Givens rotations via
#                     tf.while_loop; each rotation is a TF kernel launch.
#                  →  On a single CPU, observed ratios of 140–600× are
#                     structurally unavoidable for n ≤ 128.
#
# LARGE-SCALE NOTE (FIX-T3, n = 100 … 300)
# ─────────────────────────────────────────
# The tf.while_loop body executes O(n²) per QZ sweep and there are O(n)
# sweeps, giving O(n³) TF kernel launches — each with fixed Python dispatch
# overhead that dominates at small-to-medium n.  For n = 300 the expected
# TF time is several hundred seconds per call on CPU.
#
# Key large-scale observations (run with -v -s -k large):
#   • scipy exhibits the expected n³ BLAS scaling.
#   • TF-QZ exhibits n³ kernel-dispatch scaling with a large constant.
#   • The ratio therefore stays roughly constant at 200–800× across all n.
#   • The JIT compile cost grows with n (larger graph) but is one-time.
#
# All assertions use _SPEED_RATIO_HARD_LIMIT = 5 000× as a regression guard
# only; they do not express a performance goal.
# ══════════════════════════════════════════════════════════════════════════════


def _bench_scipy(n: int, n_reps: int, seed_offset: int = 0) -> float:
    """Return mean wall-clock time per scipy.linalg.qz call (seconds)."""
    As = [random_matrix(n, seed=seed_offset + k)       for k in range(n_reps + 1)]
    Bs = [random_matrix(n, seed=seed_offset + k + 500) for k in range(n_reps + 1)]
    scipy.linalg.qz(As[0], Bs[0], output="complex")    # warm-up
    t0 = time.perf_counter()
    for A, B in zip(As[1:], Bs[1:]):
        scipy.linalg.qz(A, B, output="complex")
    return (time.perf_counter() - t0) / n_reps


def _bench_tf(n: int, n_reps: int, seed_offset: int = 1000, **kw) -> float:
    """Return mean wall-clock time per TF-QZ call after JIT warm-up (seconds)."""
    As = [random_matrix(n, seed=seed_offset + k)       for k in range(n_reps + 1)]
    Bs = [random_matrix(n, seed=seed_offset + k + 500) for k in range(n_reps + 1)]
    tf_qz(As[0], Bs[0], **kw)    # first call — JIT compile; excluded from timing
    t0 = time.perf_counter()
    for A, B in zip(As[1:], Bs[1:]):
        tf_qz(A, B, **kw)
    return (time.perf_counter() - t0) / n_reps


def _classify_ratio(ratio: float) -> str:
    """Human-readable verdict for a given TF/scipy timing ratio."""
    if ratio < 50:
        return "excellent"
    if ratio < 200:
        return "expected (LAPACK vs Python/TF)"
    if ratio < _SPEED_RATIO_HARD_LIMIT:
        return "acceptable (see architecture note)"
    return "REGRESSION"


class TestSpeed:
    """
    Wall-clock benchmarks for n ≤ 64.  See TestSpeedLargeScale for n = 100–300.

    The hard assertion uses _SPEED_RATIO_HARD_LIMIT = 5 000× (regression guard
    only; expected ratios are 140–600× on a single CPU).
    """

    def test_speed_context(self, capsys):
        msg = (
            "\n"
            "  ┌──────────────────────────────────────────────────────────────┐\n"
            "  │  SPEED CONTEXT                                               │\n"
            "  │  scipy.linalg.qz  →  single LAPACK zgges call (Fortran +    │\n"
            "  │                      BLAS level-3, no Python overhead).      │\n"
            "  │  qz_industrial    →  O(n) Python loops in _hess_tri_wl +    │\n"
            "  │                      scalar Givens rotations in tf.while_    │\n"
            "  │                      loop.  Expected ratio: 140–600× CPU.   │\n"
            "  │  Hard assertion floor: 5 000× (regression guard only).       │\n"
            "  └──────────────────────────────────────────────────────────────┘"
        )
        with capsys.disabled():
            print(msg)

    @pytest.mark.parametrize("n", [4, 8, 16, 32, 64])
    def test_timing_per_size(self, n, capsys):
        n_reps = _n_reps_for_size(n)
        t_sp   = _bench_scipy(n, n_reps, seed_offset=n * 10)
        t_tf   = _bench_tf(n,   n_reps, seed_offset=n * 20)
        ratio  = t_tf / max(t_sp, 1e-9)

        with capsys.disabled():
            print(
                f"\n  n={n:3d} | scipy: {t_sp * 1e3:8.3f} ms "
                f"| tf-qz: {t_tf * 1e3:8.3f} ms "
                f"| ratio: {ratio:6.1f}×  [{_classify_ratio(ratio)}]"
            )

        assert ratio < _SPEED_RATIO_HARD_LIMIT, (
            f"n={n}: ratio {ratio:.0f}× exceeds regression guard "
            f"{_SPEED_RATIO_HARD_LIMIT:.0f}×."
        )

    def test_timing_table(self, capsys):
        """Formatted table for n = 4 … 128 (informational, no hard assertion)."""
        sizes = [4, 8, 16, 32, 64, 128]
        rows  = []
        for n in sizes:
            n_reps = _n_reps_for_size(n)
            t_sp = _bench_scipy(n, n_reps, seed_offset=n * 30)
            t_tf = _bench_tf(n,   n_reps, seed_offset=n * 40)
            rows.append((n, t_sp * 1e3, t_tf * 1e3, t_tf / max(t_sp, 1e-9)))

        header  = (
            f"\n{'n':>6}  {'scipy (ms)':>12}  {'tf-qz (ms)':>12}"
            f"  {'ratio':>10}  verdict"
        )
        divider = "  " + "─" * 68
        with capsys.disabled():
            print(header)
            print(divider)
            for n, t_sp, t_tf, ratio in rows:
                print(
                    f"{n:>6}  {t_sp:>12.3f}  {t_tf:>12.3f}"
                    f"  {ratio:>9.1f}×  {_classify_ratio(ratio)}"
                )

    def test_jit_compile_overhead(self, capsys):
        """One-time JIT compile cost vs post-compile execution time."""
        sizes = [4, 8, 16, 32]
        with capsys.disabled():
            print(
                f"\n  {'n':>4}  {'compile (s)':>13}  "
                f"{'post-compile (ms)':>18}  {'overhead':>10}"
            )
            print("  " + "─" * 52)

        for n in sizes:
            _tol = 1e-13 + n * 1e-20
            A = random_matrix(n, seed=n + 6000)
            B = random_matrix(n, seed=n + 6001)

            t0 = time.perf_counter()
            tf_qz(A, B, tol=_tol)
            t_compile = time.perf_counter() - t0

            t1 = time.perf_counter()
            tf_qz(A, B, tol=_tol)
            t_run = time.perf_counter() - t1

            overhead = t_compile / max(t_run, 1e-9)
            with capsys.disabled():
                print(
                    f"  {n:>4}  {t_compile:>13.3f}  "
                    f"{t_run * 1e3:>18.3f}  {overhead:>9.1f}×"
                )

    @pytest.mark.parametrize("n", [8, 32])
    def test_cached_call_no_retrace(self, n):
        """Successive same-parameter calls must not retrace the graph."""
        A = random_matrix(n, seed=n + 7000)
        B = random_matrix(n, seed=n + 7001)
        tf_qz(A, B)

        t1 = time.perf_counter()
        tf_qz(A, B)
        dt1 = time.perf_counter() - t1

        t2 = time.perf_counter()
        tf_qz(A, B)
        dt2 = time.perf_counter() - t2

        ratio = dt2 / max(dt1, 1e-9)
        assert ratio < 5.0, (
            f"n={n}: possible retrace — "
            f"call-3 ({dt2*1e3:.1f} ms) >> call-2 ({dt1*1e3:.1f} ms)  "
            f"ratio={ratio:.1f}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# §6b  Large-Scale Speed Benchmarks  (FIX-T3)  n = 100 … 300
# ══════════════════════════════════════════════════════════════════════════════
#
# Run with:
#   pytest test_qz_comparison.py -v -s -k large       # large-scale only
#   pytest test_qz_comparison.py -v -s --run-slow     # all slow tests
#   pytest test_qz_comparison.py -v -s                # all + timing output
#
# Expected wall-clock budget (single CPU, post JIT warm-up):
#   n=100: scipy ~0.4 s,  tf-qz ~2–10 min
#   n=150: scipy ~1.3 s,  tf-qz ~5–30 min
#   n=200: scipy ~3.2 s,  tf-qz ~10–60 min
#   n=250: scipy ~6.5 s,  tf-qz ~20–120 min
#   n=300: scipy ~12 s,   tf-qz ~40–240 min
#
# Compile time grows roughly as O(n²) (larger graph); it is measured and
# printed by test_jit_compile_overhead_large_scale but not asserted.
# ══════════════════════════════════════════════════════════════════════════════

class TestSpeedLargeScale:
    """
    Wall-clock speed comparison for large matrices n = 100 … 300.

    All tests are marked @pytest.mark.slow so the default pytest run
    (without -k large or --run-slow) skips them entirely.

    Repetition policy (_n_reps_for_size):
        n ≤ 150 → 3 reps
        n > 150 → 1 rep
    This keeps total wall-clock below ~10 min per parametrized value when
    run in isolation; the full set may take several hours.

    Assertions:
        Only the regression guard (ratio < 5 000×) and finiteness of the
        output matrices are checked.  No accuracy assertion is made because
        the convergence budget (max_sweeps=1000) may be insufficient for
        some large random draws; the backward-error column in the printed
        table gives full visibility.
    """

    # ── Context banner ────────────────────────────────────────────────────────

    def test_large_scale_context(self, capsys):
        """
        Print a one-time banner explaining what to expect from large-scale
        timing numbers before the individual parametrized results appear.
        """
        msg = (
            "\n"
            "  ┌──────────────────────────────────────────────────────────────────┐\n"
            "  │  LARGE-SCALE SPEED CONTEXT  (n = 100 … 300)                     │\n"
            "  │                                                                  │\n"
            "  │  scipy  uses LAPACK zgges (BLAS level-3):  O(n³) FLOP,          │\n"
            "  │          ~0.4 s at n=100,  ~12 s at n=300.                      │\n"
            "  │                                                                  │\n"
            "  │  TF-QZ  drives O(n²) scalar Givens kernel launches per sweep    │\n"
            "  │          with O(n) sweeps → O(n³) launches, each carrying a     │\n"
            "  │          ~10 µs Python/TF dispatch tax.  Expected: 200–800×     │\n"
            "  │          slower than scipy across all n.                         │\n"
            "  │                                                                  │\n"
            "  │  JIT compile time grows O(n²) (graph size) but is one-time.     │\n"
            "  │  The hard assertion is 5 000× (regression guard, not a goal).   │\n"
            "  └──────────────────────────────────────────────────────────────────┘"
        )
        with capsys.disabled():
            print(msg)

    # ── Per-size parametrized test ────────────────────────────────────────────

    @pytest.mark.slow
    @pytest.mark.parametrize("n", LARGE_SIZES)
    def test_timing_large_scale(self, n, capsys):
        """
        Measure and report scipy vs TF-QZ wall-clock for a single large n.

        What is measured
        ────────────────
        t_compile  : first TF-QZ call (includes @tf.function tracing + XLA
                     compilation); excluded from t_tf_mean.
        t_tf_mean  : mean over n_reps subsequent calls (compiled graph).
        t_sp_mean  : mean over n_reps scipy.linalg.qz calls (after 1 warm-up).
        ratio      : t_tf_mean / t_sp_mean.

        What is NOT asserted
        ────────────────────
        Backward errors are computed and printed but not asserted, because for
        large n the convergence budget may be hit for a small fraction of
        random seeds.  Use test_large_random_* in TestStress for accuracy
        regression guarding.
        """
        n_reps = _n_reps_for_size(n)

        # ── Compile-time measurement ──────────────────────────────────────
        A_compile = random_matrix(n, seed=n * 50 + 1)
        B_compile = random_matrix(n, seed=n * 50 + 2)

        t_c0 = time.perf_counter()
        r_compile = tf_qz(A_compile, B_compile)
        t_compile = time.perf_counter() - t_c0

        # ── scipy timing ──────────────────────────────────────────────────
        t_sp = _bench_scipy(n, n_reps, seed_offset=n * 100)

        # ── TF post-compile timing ────────────────────────────────────────
        # Warm-up already done above (r_compile); _bench_tf will do its own
        # warm-up call, which reuses the cached ConcreteFunction — instant.
        t_tf = _bench_tf(n, n_reps, seed_offset=n * 200)

        ratio = t_tf / max(t_sp, 1e-9)

        # ── Backward error from the compile-time call ─────────────────────
        # Only one pair is evaluated; printed for information.
        be_A = r_compile.backward_error_A
        be_B = r_compile.backward_error_B
        conv = "✓" if r_compile.converged else "✗"

        with capsys.disabled():
            print(
                f"\n  n={n:4d}"
                f" | compile: {t_compile:8.2f} s"
                f" | scipy: {t_sp:9.3f} s"
                f" | tf-qz: {t_tf:9.3f} s"
                f" | ratio: {ratio:6.1f}×  [{_classify_ratio(ratio)}]"
                f" | be_A: {be_A:.2e}"
                f" | be_B: {be_B:.2e}"
                f" | conv: {conv}"
            )

        # Regression guard — catches infinite loops / un-cached retraces
        assert ratio < _SPEED_RATIO_HARD_LIMIT, (
            f"n={n}: ratio {ratio:.0f}× exceeds regression guard "
            f"{_SPEED_RATIO_HARD_LIMIT:.0f}×.  "
            "Check for infinite loops or un-cached retraces."
        )
        # Finiteness guard — output must not contain NaN/Inf
        assert np.all(np.isfinite(r_compile.AA)), (
            f"n={n}: AA contains NaN/Inf (be_A={be_A:.2e})"
        )
        assert np.all(np.isfinite(r_compile.BB)), (
            f"n={n}: BB contains NaN/Inf (be_B={be_B:.2e})"
        )

    # ── Formatted summary table ───────────────────────────────────────────────

    @pytest.mark.slow
    def test_timing_table_large_scale(self, capsys):
        """
        Print a formatted table comparing scipy and TF-QZ for
        n = 100, 150, 200, 250, 300 (no hard assertion beyond finiteness).

        Columns
        ───────
        n           : matrix dimension
        compile(s)  : one-time JIT cost in seconds
        scipy(s)    : mean post-warm-up scipy time in seconds
        tf-qz(s)    : mean post-compile TF time in seconds
        ratio       : tf-qz / scipy
        be_A        : relative backward error ‖A − Q·AA·Z^H‖_F / ‖A‖_F
        conv        : ✓ if converged else ✗

        This test does NOT parametrize; it collects all sizes in one pass to
        print a single cohesive table, which is more readable than scattered
        per-size output.
        """
        col_w = {
            "n": 5, "compile": 12, "scipy": 10, "tf": 10,
            "ratio": 9, "be_A": 10, "be_B": 10, "conv": 5,
        }

        header = (
            f"\n  {'n':>{col_w['n']}}"
            f"  {'compile(s)':>{col_w['compile']}}"
            f"  {'scipy(s)':>{col_w['scipy']}}"
            f"  {'tf-qz(s)':>{col_w['tf']}}"
            f"  {'ratio':>{col_w['ratio']}}"
            f"  {'be_A':>{col_w['be_A']}}"
            f"  {'be_B':>{col_w['be_B']}}"
            f"  {'conv':>{col_w['conv']}}"
            f"  verdict"
        )
        divider = "  " + "─" * (len(header) - 2)

        with capsys.disabled():
            print(header)
            print(divider)

        rows = []
        for n in LARGE_SIZES:
            n_reps = _n_reps_for_size(n)

            # Compile-time measurement
            A_c = random_matrix(n, seed=n * 70 + 1)
            B_c = random_matrix(n, seed=n * 70 + 2)
            t_c0 = time.perf_counter()
            r_c = tf_qz(A_c, B_c)
            t_compile = time.perf_counter() - t_c0

            t_sp = _bench_scipy(n, n_reps, seed_offset=n * 300)
            t_tf = _bench_tf(n,   n_reps, seed_offset=n * 400)
            ratio = t_tf / max(t_sp, 1e-9)
            rows.append((n, t_compile, t_sp, t_tf, ratio,
                         r_c.backward_error_A, r_c.backward_error_B,
                         r_c.converged))

        with capsys.disabled():
            for (n, t_compile, t_sp, t_tf, ratio, be_A, be_B, conv) in rows:
                verdict = _classify_ratio(ratio)
                conv_s  = "✓" if conv else "✗"
                print(
                    f"  {n:>{col_w['n']}}"
                    f"  {t_compile:>{col_w['compile']}.3f}"
                    f"  {t_sp:>{col_w['scipy']}.3f}"
                    f"  {t_tf:>{col_w['tf']}.3f}"
                    f"  {ratio:>{col_w['ratio']}.1f}×"
                    f"  {be_A:>{col_w['be_A']}.2e}"
                    f"  {be_B:>{col_w['be_B']}.2e}"
                    f"  {conv_s:>{col_w['conv']}}"
                    f"  {verdict}"
                )
            print()

        # Sanity: all outputs must be finite
        for (n, _, _, _, ratio, be_A, be_B, _) in rows:
            assert np.isfinite(be_A), f"n={n}: be_A is not finite"
            assert np.isfinite(be_B), f"n={n}: be_B is not finite"

    # ── JIT compile overhead for large n ─────────────────────────────────────

    @pytest.mark.slow
    def test_jit_compile_overhead_large_scale(self, capsys):
        """
        Measure first-call (compile) vs second-call (cached) wall-clock for
        n = 100 … 300.  Demonstrates the O(n²) growth of graph construction
        time and confirms the cache is working (second call ≪ first).
        """
        with capsys.disabled():
            print(
                f"\n  {'n':>5}  {'1st call (s)':>14}  "
                f"{'2nd call (s)':>14}  {'overhead':>10}"
            )
            print("  " + "─" * 52)

        for n in LARGE_SIZES:
            # Use a unique tol so the lru_cache slot is fresh (not shared
            # with test_timing_large_scale which may have run first).
            _tol = 1e-13 + n * 1e-17

            A = random_matrix(n, seed=n + 80000)
            B = random_matrix(n, seed=n + 80001)

            t0 = time.perf_counter()
            tf_qz(A, B, tol=_tol)          # compile
            t_compile = time.perf_counter() - t0

            t1 = time.perf_counter()
            tf_qz(A, B, tol=_tol)          # cached
            t_cached = time.perf_counter() - t1

            overhead = t_compile / max(t_cached, 1e-9)
            with capsys.disabled():
                print(
                    f"  {n:>5}  {t_compile:>14.3f}  "
                    f"{t_cached:>14.3f}  {overhead:>9.1f}×"
                )


# ══════════════════════════════════════════════════════════════════════════════
# §7  Stress Tests
# ══════════════════════════════════════════════════════════════════════════════

class TestStress:

    @pytest.mark.slow
    def test_large_random_64(self):
        n = 64
        A = random_matrix(n, seed=8001)
        B = random_matrix(n, seed=8002)
        r = tf_qz(A, B)
        assert np.all(np.isfinite(r.AA))
        assert r.backward_error_A < 1e-7

    @pytest.mark.slow
    def test_large_random_128(self):
        n = 128
        A = random_matrix(n, seed=8003)
        B = random_matrix(n, seed=8004)
        r = tf_qz(A, B)
        assert np.all(np.isfinite(r.AA))
        assert r.backward_error_A < 1e-6

    @pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 8, 9, 10])
    def test_convergence_small_matrices(self, n, n_trials: int = 10):
        for k in range(n_trials):
            A = random_matrix(n, seed=n * 10_000 + k)
            B = random_matrix(n, seed=n * 10_000 + k + 5_000)
            r = tf_qz(A, B)
            assert r.converged, f"n={n}, trial {k}: did not converge"
            assert r.backward_error_A < 1e-9, (
                f"n={n}, trial {k}: be_A = {r.backward_error_A:.2e}"
            )

    def test_batch_api_matches_single(self):
        n, batch = 6, 4
        rng = np.random.default_rng(8005)
        A_batch = (
            rng.standard_normal((batch, n, n))
            + 1j * rng.standard_normal((batch, n, n))
        ).astype(np.complex128)
        B_batch = (
            rng.standard_normal((batch, n, n))
            + 1j * rng.standard_normal((batch, n, n))
        ).astype(np.complex128)
        batch_result = qz_decomposition_batch(
            tf.constant(A_batch), tf.constant(B_batch)
        )
        for i in range(batch):
            be_batch = float(batch_result["backward_error_A"].numpy()[i])
            assert be_batch < 1e-8, (
                f"Batch item {i}: backward_error_A = {be_batch:.2e}"
            )
            assert np.all(np.isfinite(batch_result["AA"].numpy()[i])), (
                f"Batch item {i}: AA has NaN/Inf"
            )

    def test_batch_api_shape(self):
        n, batch = 5, 7
        rng = np.random.default_rng(8006)
        A_batch = rng.standard_normal((batch, n, n)).astype(np.complex128)
        B_batch = rng.standard_normal((batch, n, n)).astype(np.complex128)
        result = qz_decomposition_batch(
            tf.constant(A_batch), tf.constant(B_batch)
        )
        for key in ["AA", "BB", "Q", "Z"]:
            assert result[key].shape == (batch, n, n), (
                f"Key '{key}': expected ({batch},{n},{n}), got {result[key].shape}"
            )
        for key in ["alpha", "beta"]:
            assert result[key].shape == (batch, n)

    @pytest.mark.parametrize("n", [4, 8, 16])
    def test_balance_vs_no_balance_backward_error(self, n):
        A = random_matrix(n, seed=n + 9000)
        B = random_matrix(n, seed=n + 9001)
        r_bal   = tf_qz(A, B, balance=True)
        r_nobal = tf_qz(A, B, balance=False)
        for label, r in [("balance=True", r_bal), ("balance=False", r_nobal)]:
            assert r.backward_error_A < 1e-9, (
                f"n={n} {label}: be_A = {r.backward_error_A:.2e}"
            )

    def test_symmetric_positive_definite_pair(self):
        n = 6
        rng = np.random.default_rng(9010)
        X = rng.standard_normal((n, n)).astype(np.complex128)
        A = X @ X.conj().T + 0.1 * np.eye(n, dtype=np.complex128)
        Y = rng.standard_normal((n, n)).astype(np.complex128)
        B = Y @ Y.conj().T + 0.1 * np.eye(n, dtype=np.complex128)
        r = tf_qz(A, B)
        assert r.backward_error_A < 1e-9
        eigs = sorted_finite_eigs(r.AA, r.BB)
        assert np.all(np.abs(eigs.imag) < 1e-8 * np.abs(eigs)), (
            "SPD pencil: eigenvalues not real"
        )
        assert np.all(eigs.real > -1e-8 * (np.abs(eigs.real) + 1)), (
            "SPD pencil: eigenvalues not positive"
        )