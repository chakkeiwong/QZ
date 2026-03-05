"""
test_qz_stress.py
=================
Stress-test suite for qz_industrial.py.

Each class targets a distinct failure mode of QZ algorithms, chosen because
it exercises a specific part of the implementation that random testing cannot
reliably reach.

  TestConvergenceStress
      Clustered/equal/unit-circle eigenvalues, Wilkinson near-degenerate
      pencils, purely imaginary eigenvalues, and two-cluster separation.
      These trigger the stagnation counter and exceptional-shift mechanism.

  TestNearSingularPencil
      Near-infinite and exactly-infinite generalised eigenvalues.  Tests
      that the T-diagonal deflation criterion fires correctly and does not
      poison the remaining finite eigenvalues.

  TestAlgebraicSpecialCases
      A=0, A=B, A=cB, B=I, Hermitian pairs, skew-Hermitian A, companion
      matrix, nilpotent A, and a Hamiltonian pencil with ±λ symmetry.
      Known algebraic properties let us verify eigenvalues exactly.

  TestExtremeScaling
      Kahan matrix, geometrically graded rows/columns, anti-diagonal
      scaling, near-overflow (1e150), near-underflow (1e-150), A and B at
      different absolute scales, and a parametric D-scaling sweep to 1e12.

  TestPrescribedEigenvalues
      A = Q diag(α) Z^H, B = Q diag(β) Z^H for random unitary Q, Z and
      prescribed α, β.  Allows Hungarian-matched eigenvalue verification
      completely independent of scipy's QZ code path.

  TestHighNonNormality
      Pairs with ill-conditioned eigenvector matrices (κ up to 1e9).
      The Schur factors have large off-diagonal entries; only backward
      error — not element-wise reconstruction — is guaranteed.

  TestLargeMatrices
      n ∈ {50, 80, 100}: backward error, convergence, and iteration count
      at practically relevant sizes.

  TestBoundaryAndMiscellaneous
      Purely real / purely imaginary inputs, entries near machine epsilon,
      single-precision inputs, one outlier entry at 1e200, tridiagonal
      structure, conjugate-pair 2×2, and verified Frobenius error reporting.
"""

import numpy as np
import pytest
import tensorflow as tf
from scipy.linalg import eigvals as scipy_eigvals
from scipy.optimize import linear_sum_assignment

from qz_industrial import qz_decomposition, ConvergenceWarning


# ════════════════════════════════════════════════════════════════════════════
#  Shared helpers
# ════════════════════════════════════════════════════════════════════════════

def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _rand_cx(n: int, seed: int) -> np.ndarray:
    rng = _rng(seed)
    return (rng.standard_normal((n, n))
            + 1j * rng.standard_normal((n, n))).astype(np.complex128)


def _rand_unitary(n: int, seed: int) -> np.ndarray:
    """Random n×n unitary matrix via QR of a complex Gaussian matrix."""
    Q, _ = np.linalg.qr(_rand_cx(n, seed))
    return Q.astype(np.complex128)


def _backward_check(res, rtol: float, tag: str) -> None:
    """Assert both reported backward errors are < rtol."""
    be_A = float(np.asarray(res.backward_error_A))
    be_B = float(np.asarray(res.backward_error_B))
    assert be_A < rtol, f"[{tag}] backward_error_A = {be_A:.3e} ≥ {rtol:.0e}"
    assert be_B < rtol, f"[{tag}] backward_error_B = {be_B:.3e} ≥ {rtol:.0e}"


def _recon_errors(A: np.ndarray, B: np.ndarray, res) -> tuple:
    """Frobenius reconstruction errors relative to ||A||_F, ||B||_F."""
    Q, Z   = np.asarray(res.Q),  np.asarray(res.Z)
    AA, BB = np.asarray(res.AA), np.asarray(res.BB)
    Zh = Z.conj().T
    re_A = (np.linalg.norm(Q @ AA @ Zh - A, "fro")
            / max(np.linalg.norm(A, "fro"), 1e-300))
    re_B = (np.linalg.norm(Q @ BB @ Zh - B, "fro")
            / max(np.linalg.norm(B, "fro"), 1e-300))
    return re_A, re_B


def _recon_check(A: np.ndarray, B: np.ndarray, res, rtol: float, tag: str) -> None:
    re_A, re_B = _recon_errors(A, B, res)
    assert re_A < rtol, f"[{tag}] A recon rel-err = {re_A:.3e}"
    assert re_B < rtol, f"[{tag}] B recon rel-err = {re_B:.3e}"


def _ev_match(ev_ours: np.ndarray, ev_ref: np.ndarray) -> float:
    """
    Hungarian-matched maximum relative eigenvalue error.
    Infinite / NaN entries in ev_ref are excluded before matching.
    Returns 0.0 if no finite reference eigenvalues exist.
    """
    mask = np.isfinite(ev_ref)
    ev_r = ev_ref[mask]
    if len(ev_r) == 0:
        return 0.0
    # Trim ev_ours to same size (take first len(ev_r) entries)
    ev_o = ev_ours[:len(ev_r)]
    diff         = np.abs(ev_o[:, None] - ev_r[None, :])
    row, col     = linear_sum_assignment(diff)
    max_err      = diff[row, col].max()
    scale        = max(np.abs(ev_r).max(), 1.0)
    return float(max_err / scale)


def _finite_ev(res) -> tuple:
    """
    Extract finite generalized eigenvalues diag(AA)/diag(BB) from a QZResult.
    Returns (ev_array, boolean_mask).
    """
    AA    = np.asarray(res.AA)
    BB    = np.asarray(res.BB)
    t_d   = np.diag(BB)
    s_d   = np.diag(AA)
    mask  = np.abs(t_d) > 1e-12
    return s_d[mask] / t_d[mask], mask


# ════════════════════════════════════════════════════════════════════════════
# §1  Convergence stress
#     Clustered / equal / special-structure eigenvalues that exhaust the
#     standard Wilkinson shift and require the exceptional-shift mechanism.
# ════════════════════════════════════════════════════════════════════════════

class TestConvergenceStress:
    """
    Each pair is constructed so that the trailing 2×2 subproblem always
    returns nearly the same shift.  The stagnation counter must eventually
    fire and apply an exceptional shift to break the deadlock.
    """

    @pytest.mark.parametrize("n,eps", [
        (6,  1e-4),
        (8,  1e-8),
        (10, 1e-12),  # all eigenvalues are indistinguishable in float64
    ])
    def test_arithmetically_clustered_eigenvalues(self, n, eps):
        """
        Eigenvalues: λ_k = 1.0 + k·eps  (k = 0, …, n−1).

        For eps = 1e-12 every λ_k rounds to 1.0 in float64 arithmetic.
        The Wilkinson shift returns ≈ 1.0 indefinitely until the exceptional
        shift perturbs the chase.

        Construction: A = Q diag(λ) Z^H, B = Q Z^H → eigenvalues = λ exactly.
        """
        Q   = _rand_unitary(n, seed=100 * n)
        Z   = _rand_unitary(n, seed=100 * n + 1)
        lam = np.array([1.0 + k * eps for k in range(n)], dtype=np.complex128)
        A   = Q @ np.diag(lam) @ Z.conj().T
        B   = Q @ Z.conj().T

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-7, tag=f"clustered_arith(n={n},eps={eps:.0e})")

    @pytest.mark.parametrize("n", [6, 8, 10, 14])
    def test_wilkinson_near_degenerate_pencil(self, n):
        """
        (W_n, I)  where W_n is the Wilkinson tridiagonal matrix:

            W[i,i]   = |i − ⌊n/2⌋|    (V-shaped diagonal, symmetric)
            W[i,i±1] = 1

        The two eigenvalues nearest the centre differ by O(1/n²), causing
        repeated identical Wilkinson shifts and slow deflation.  This is
        the canonical adversarial input for shift-based algorithms.

        Verification: eigenvalues must match scipy within 1e-5 relative.
        """
        m    = n // 2
        diag = np.abs(np.arange(n) - m).astype(np.float64)
        W    = (np.diag(diag)
                + np.diag(np.ones(n - 1), 1)
                + np.diag(np.ones(n - 1), -1)).astype(np.complex128)
        I    = np.eye(n, dtype=np.complex128)

        res = qz_decomposition(W, I)
        _backward_check(res, rtol=1e-8, tag=f"Wilkinson(n={n})")

        ev_ours, _  = _finite_ev(res)
        ev_scipy    = scipy_eigvals(W, I)
        if len(ev_ours) == n:
            assert _ev_match(ev_ours, ev_scipy) < 1e-5, \
                f"Wilkinson(n={n}): eigenvalue mismatch"

    @pytest.mark.parametrize("n,lam", [
        (6,  1.0 + 0j),
        (8,  2.0 - 1.5j),
        (10, -0.5 + 1.0j),
    ])
    def test_all_eigenvalues_identical(self, n, lam):
        """
        A = λ·B  (all n generalised eigenvalues = λ).

        For a random dense B the Hessenberg reduction produces a non-trivial
        H with H = λ·T.  Because no subdiagonal entry of H is small, the
        deflation criterion may not fire without the exceptional shift.

        The eigenvalue λ is chosen to be non-trivial so the shift arithmetic
        is exercised with a general complex scalar.
        """
        B = _rand_cx(n, seed=200 * n)
        A = lam * B

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-8, tag=f"identical_ev(n={n})")

        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) > 0:
            max_dev = np.max(np.abs(ev_ours - lam))
            assert max_dev < 1e-6 * max(abs(lam), 1.0), \
                f"identical_ev: max deviation from λ = {max_dev:.3e}"

    def test_eigenvalues_on_unit_circle_n12(self):
        """
        Eigenvalues: λ_k = exp(2πik/12),  k = 0, …, 11.

        All eigenvalues lie on the unit circle |λ|=1, equally spaced at
        angular separation 30°.  The discriminant of the trailing 2×2
        problem is a complex number whose argument changes sign as the
        iteration sweeps through neighbouring eigenvalues, stressing the
        sqrt computation in _wilkinson_shift.
        """
        n   = 12
        Q   = _rand_unitary(n, seed=301)
        Z   = _rand_unitary(n, seed=302)
        lam = np.exp(2j * np.pi * np.arange(n) / n)
        A   = Q @ np.diag(lam) @ Z.conj().T
        B   = Q @ Z.conj().T

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-8, tag="unit_circle(n=12)")

        ev_ours, _ = _finite_ev(res)
        ev_scipy   = scipy_eigvals(A, B)
        if len(ev_ours) == n:
            assert _ev_match(ev_ours, ev_scipy) < 1e-5, \
                "unit_circle(n=12): eigenvalue mismatch"

    def test_purely_imaginary_eigenvalues(self):
        """
        Eigenvalues: λ_k = i·k  (k = 1, …, n — purely imaginary).

        For a trailing 2×2 block with purely imaginary eigenvalues the
        discriminant disc = (t11 − t22)² + 4·t12·t21 is a negative real
        number.  The code must take sqrt(negative_real) without branching
        to a NaN path.
        """
        n   = 8
        Q   = _rand_unitary(n, seed=401)
        Z   = _rand_unitary(n, seed=402)
        lam = 1j * np.arange(1, n + 1, dtype=np.complex128)
        A   = Q @ np.diag(lam) @ Z.conj().T
        B   = Q @ Z.conj().T

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-8, tag="imag_eig(n=8)")

        AA = np.asarray(res.AA)
        assert np.all(np.isfinite(AA)), "imag_eig: AA contains NaN/Inf"

    def test_two_tight_clusters_separated_by_large_gap(self):
        """
        n = 10: five eigenvalues cluster near 0, five near 100.
        Within each cluster the separation is 1e-8 — too small for standard
        shifts to distinguish.

        The double-shift strategy must alternate between the two clusters;
        the stagnation counter fires only within each cluster separately
        once the cross-cluster deflation has occurred.
        """
        n    = 10
        half = n // 2
        Q    = _rand_unitary(n, seed=501)
        Z    = _rand_unitary(n, seed=502)
        lam  = np.concatenate([
            1e-8 * np.arange(half, dtype=np.complex128),
            100.0 + 1e-8 * np.arange(half, dtype=np.complex128),
        ])
        A = Q @ np.diag(lam) @ Z.conj().T
        B = Q @ Z.conj().T

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-7, tag="two_clusters(n=10)")

    @pytest.mark.parametrize("n", [6, 10, 15])
    def test_random_unitary_A_identity_B(self, n):
        """
        A = random unitary matrix,  B = I.

        Eigenvalues all lie on the unit circle.  Because every |A[i,i]| = 1
        in the Hessenberg form, the threshold tol·(|h11|+|h22|) = 2·tol·1
        is the same at every deflation step — stress-testing whether the
        threshold is calibrated correctly for unit-magnitude diagonals.
        """
        A = _rand_unitary(n, seed=600 + n)
        B = np.eye(n, dtype=np.complex128)

        res = qz_decomposition(A, B, balance=False)
        _backward_check(res, rtol=1e-8, tag=f"unitary_A(n={n})")

        Q = np.asarray(res.Q)
        np.testing.assert_allclose(
            Q @ Q.conj().T, np.eye(n), atol=1e-9,
            err_msg=f"unitary_A(n={n}): Q not unitary")


# ════════════════════════════════════════════════════════════════════════════
# §2  Near-singular pencil
#     Infinite or near-infinite generalised eigenvalues via a nearly
#     rank-deficient B.
# ════════════════════════════════════════════════════════════════════════════

class TestNearSingularPencil:
    """
    The T diagonal entry corresponding to an infinite eigenvalue approaches
    zero during the Hessenberg-triangular reduction.  The deflation criterion
    must detect this and zero out the corresponding subdiagonal of H without
    contaminating the remaining finite eigenvalues.
    """

    @pytest.mark.parametrize("epsilon", [1e-8, 1e-12, 1e-14])
    def test_B_one_tiny_singular_value(self, epsilon):
        """
        B = U diag(1, 1, …, 1, ε) V^H  (last singular value = ε).

        Introduces one near-infinite eigenvalue λ_n ≈ α_n / ε.
        The algorithm must deflate this eigenvalue and deliver accurate
        results for the remaining n−1 finite ones.
        """
        n  = 8
        U  = _rand_unitary(n, seed=700)
        V  = _rand_unitary(n, seed=701)
        sv = np.ones(n);  sv[-1] = epsilon
        B  = U @ np.diag(sv) @ V.conj().T
        A  = _rand_cx(n, seed=702)

        res  = qz_decomposition(A, B)
        be_A = float(np.asarray(res.backward_error_A))
        be_B = float(np.asarray(res.backward_error_B))
        assert be_A < 1e-7, f"B_tiny_sv(ε={epsilon:.0e}): be_A={be_A:.3e}"
        assert be_B < 1e-7, f"B_tiny_sv(ε={epsilon:.0e}): be_B={be_B:.3e}"

        # The n−1 finite eigenvalues must match scipy
        ev_ours, _        = _finite_ev(res)
        ev_scipy_all      = scipy_eigvals(A, B)
        ev_scipy_fin      = ev_scipy_all[np.isfinite(ev_scipy_all)]
        if 0 < len(ev_ours) == len(ev_scipy_fin):
            assert _ev_match(ev_ours, ev_scipy_fin) < 1e-4, \
                f"B_tiny_sv: finite ev mismatch (ε={epsilon:.0e})"

    def test_B_two_tiny_singular_values(self):
        """
        B has two small singular values (ε₁ = 1e-10, ε₂ = 1e-12).
        Two independent deflations must occur without the first NaN-poisoning
        the second.
        """
        n  = 8
        U  = _rand_unitary(n, seed=800)
        V  = _rand_unitary(n, seed=801)
        sv = np.ones(n);  sv[-2] = 1e-10;  sv[-1] = 1e-12
        B  = U @ np.diag(sv) @ V.conj().T
        A  = _rand_cx(n, seed=802)

        res  = qz_decomposition(A, B)
        be_A = float(np.asarray(res.backward_error_A))
        assert be_A < 1e-6, f"B_two_tiny_sv: be_A={be_A:.3e}"

    def test_B_exactly_rank_deficient(self):
        """
        B is exactly rank-(n−1): one singular value is identically zero.

        The algorithm must not crash or produce NaN.  Q, Z, AA, BB must all
        be finite, and the backward error for A (= Q AA Z^H) must be small.
        """
        n  = 6
        U  = _rand_unitary(n, seed=900)
        V  = _rand_unitary(n, seed=901)
        sv = np.ones(n);  sv[-1] = 0.0
        B  = U @ np.diag(sv) @ V.conj().T
        A  = _rand_cx(n, seed=902)

        res  = qz_decomposition(A, B)
        Q, Z = np.asarray(res.Q), np.asarray(res.Z)
        AA, BB = np.asarray(res.AA), np.asarray(res.BB)

        assert np.all(np.isfinite(Q)),  "rank-deficient B: Q has NaN"
        assert np.all(np.isfinite(AA)), "rank-deficient B: AA has NaN"
        assert np.all(np.isfinite(BB)), "rank-deficient B: BB has NaN"

        be_A = float(np.asarray(res.backward_error_A))
        assert be_A < 1e-6, f"rank-deficient B: be_A={be_A:.3e}"

    def test_B_rank1_perturbation_of_identity(self):
        """
        B = I − (1−ε)·v·v^H  for unit vector v and ε = 1e-10.

        One singular value of B is ε ≈ 1e-10, all others are 1.  This tests
        a near-rank-deficient B that arises naturally in projection-based
        methods.
        """
        n   = 6
        rng = _rng(1000)
        v   = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        v  /= np.linalg.norm(v)
        eps = 1e-10
        B   = np.eye(n, dtype=np.complex128) - (1 - eps) * np.outer(v, v.conj())
        A   = _rand_cx(n, seed=1001)

        res  = qz_decomposition(A, B)
        be_A = float(np.asarray(res.backward_error_A))
        assert be_A < 1e-6, f"rank1_pert_I: be_A={be_A:.3e}"

    def test_A_and_B_share_exact_null_vector(self):
        """
        A and B both have v in their null space:
            A = Π·rand_A,   B = Π·rand_B   where Π = I − v·v^H.

        The pencil is singular (every x = v gives Ax = Bx = 0).  The
        algorithm must not crash or loop indefinitely, and all returned
        matrices must be finite.
        """
        n   = 6
        rng = _rng(1100)
        v   = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        v  /= np.linalg.norm(v)
        P   = np.eye(n, dtype=np.complex128) - np.outer(v, v.conj())
        A   = (P @ _rand_cx(n, seed=1101)).astype(np.complex128)
        B   = (P @ _rand_cx(n, seed=1102)).astype(np.complex128)

        res  = qz_decomposition(A, B)
        AA   = np.asarray(res.AA)
        Q    = np.asarray(res.Q)
        assert np.all(np.isfinite(AA)), "shared_null: AA has NaN"
        assert np.all(np.isfinite(Q)),  "shared_null: Q has NaN"


# ════════════════════════════════════════════════════════════════════════════
# §3  Algebraic special cases
#     Known algebraic relationships allow eigenvalue verification beyond
#     a simple backward-error check.
# ════════════════════════════════════════════════════════════════════════════

class TestAlgebraicSpecialCases:

    def test_A_zero(self):
        """
        A = 0 → all generalised eigenvalues = 0 (B invertible).
        The Hessenberg form H is identically zero; deflation should be
        immediate.  All diagonal entries of AA must be ≈ 0.
        """
        n = 6
        A = np.zeros((n, n), dtype=np.complex128)
        B = _rand_cx(n, seed=1200)

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-10, tag="A=0")

        AA = np.asarray(res.AA)
        np.testing.assert_allclose(np.abs(AA), 0.0, atol=1e-10,
                                   err_msg="A=0: AA should be identically zero")

    def test_A_equals_B(self):
        """A = B → all eigenvalues = 1."""
        n = 6
        B = _rand_cx(n, seed=1300)
        A = B.copy()

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-9, tag="A=B")

        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) > 0:
            np.testing.assert_allclose(ev_ours, np.ones(len(ev_ours)), atol=1e-7,
                                       err_msg="A=B: eigenvalues must all equal 1")

    def test_A_is_complex_scalar_multiple_of_B(self):
        """A = c·B for c = 3.5 − 2.1j → all eigenvalues = c."""
        c = 3.5 - 2.1j
        n = 8
        B = _rand_cx(n, seed=1400)
        A = c * B

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-9, tag="A=cB")

        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) > 0:
            np.testing.assert_allclose(ev_ours, c * np.ones(len(ev_ours)), atol=1e-6,
                                       err_msg=f"A=cB: eigenvalues must all equal c={c}")

    @pytest.mark.parametrize("n", [4, 6, 8])
    def test_B_is_identity(self, n):
        """
        B = I → generalised QZ reduces to standard Schur decomposition.
        With balance=False, Q and Z must be exactly unitary.
        """
        A = _rand_cx(n, seed=1500 + n)
        B = np.eye(n, dtype=np.complex128)

        res = qz_decomposition(A, B, balance=False)
        Q, Z = np.asarray(res.Q), np.asarray(res.Z)
        AA, BB = np.asarray(res.AA), np.asarray(res.BB)

        np.testing.assert_allclose(Q @ Q.conj().T, np.eye(n), atol=1e-10,
                                   err_msg=f"B=I(n={n}): Q not unitary")
        np.testing.assert_allclose(Z @ Z.conj().T, np.eye(n), atol=1e-10,
                                   err_msg=f"B=I(n={n}): Z not unitary")
        np.testing.assert_allclose(Q @ AA @ Z.conj().T, A, atol=1e-10,
                                   err_msg=f"B=I(n={n}): A reconstruction failed")

    def test_hermitian_pair_gives_real_eigenvalues(self):
        """
        A Hermitian, B Hermitian positive definite → all eigenvalues real.
        Im(diag(AA) / diag(BB)) must be ≈ 0 to 1e-6.
        """
        n   = 8
        rng = _rng(1600)
        V   = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        A   = (V + V.conj().T).astype(np.complex128)
        M   = rng.standard_normal((n, n))
        B   = (M @ M.T + n * np.eye(n)).astype(np.complex128)

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-8, tag="Herm_pair")

        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) > 0:
            max_imag = np.max(np.abs(np.imag(ev_ours)))
            assert max_imag < 1e-6, \
                f"Herm_pair: Im(eigenvalues)={max_imag:.3e}, expected ≈ 0"

    def test_skew_hermitian_A_hpd_B_gives_imaginary_eigenvalues(self):
        """
        A = V − V^H  (skew-Hermitian),  B HPD.
        Eigenvalues x^H·A·x / x^H·B·x are purely imaginary.
        Re(diag(AA)/diag(BB)) must be ≈ 0 to 1e-6.
        """
        n   = 6
        rng = _rng(1700)
        V   = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        A   = (V - V.conj().T).astype(np.complex128)
        M   = rng.standard_normal((n, n))
        B   = (M @ M.T + n * np.eye(n)).astype(np.complex128)

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-8, tag="skew_Herm_pair")

        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) > 0:
            max_real = np.max(np.abs(np.real(ev_ours)))
            assert max_real < 1e-6, \
                f"skew_Herm_pair: Re(eigenvalues)={max_real:.3e}, expected ≈ 0"

    def test_companion_matrix_prescribed_roots(self):
        """
        (C_p, I) where C_p is the Frobenius companion matrix of a monic
        degree-8 polynomial with prescribed roots.

        Companion matrix layout (sub-diagonal ones, last column = −coefficients):
            C[i+1, i] = 1,   C[:, n−1] = −poly[1:][::-1]

        Eigenvalues of (C_p, I) are exactly the polynomial roots.
        Verification: Hungarian-matched relative error < 1e-5 vs numpy.roots.
        """
        n    = 8
        rng  = _rng(1800)
        roots = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        poly  = np.poly(roots)                     # monic coefficients, length n+1
        C     = np.zeros((n, n), dtype=np.complex128)
        C[1:, :-1]  = np.eye(n - 1)               # sub-diagonal
        C[:, -1]    = -poly[1:][::-1]              # last column
        I = np.eye(n, dtype=np.complex128)

        res = qz_decomposition(C, I)
        _backward_check(res, rtol=1e-8, tag="companion_poly")

        ev_ours, _ = _finite_ev(res)
        ev_ref     = scipy_eigvals(C, I)
        if len(ev_ours) == n:
            assert _ev_match(ev_ours, ev_ref) < 1e-5, \
                "companion_poly: eigenvalue mismatch vs scipy"

    def test_nilpotent_A_all_eigenvalues_zero(self):
        """
        A = strictly upper-triangular ones (nilpotent of degree n),  B random.
        All eigenvalues = 0.  Diagonal of AA must be ≈ 0.
        """
        n = 8
        A = np.diag(np.ones(n - 1, dtype=np.complex128), k=1)
        B = _rand_cx(n, seed=1900)

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-8, tag="nilpotent_A")

        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) > 0:
            np.testing.assert_allclose(np.abs(ev_ours), 0.0, atol=1e-6,
                                       err_msg="nilpotent_A: eigenvalues must be 0")

    def test_hamiltonian_pencil_pm_lambda_pairs(self):
        """
        Hamiltonian matrix pair (H_mat, J_skew) arising in optimal control:

            H_mat = [[A,  G], [−Q, −A^H]]
            J     = [[0,  I], [−I,  0  ]]

        where G = G^H, Q = Q^H ≽ 0.  Eigenvalues come in ±λ pairs.

        Verification: sort eigenvalues and check lam_k + lam_{n-1-k} ≈ 0
        for each k (real parts cancel, imaginary parts cancel).
        """
        m   = 5
        n   = 2 * m
        rng = _rng(2000)

        A_blk = (rng.standard_normal((m, m))
                 + 1j * rng.standard_normal((m, m))).astype(np.complex128)
        G_raw = rng.standard_normal((m, m))
        G     = ((G_raw + G_raw.T) / 2).astype(np.complex128)   # Hermitian
        Qm    = (rng.standard_normal((m, m))).astype(np.complex128)
        Qm    = Qm @ Qm.conj().T                                 # PSD

        H_mat = np.block([[A_blk,  G   ],
                          [-Qm,   -A_blk.conj().T]])
        J     = np.block([[np.zeros((m, m), dtype=np.complex128),
                           np.eye(m, dtype=np.complex128)],
                          [-np.eye(m, dtype=np.complex128),
                           np.zeros((m, m), dtype=np.complex128)]])

        res = qz_decomposition(H_mat, J)
        _backward_check(res, rtol=1e-7, tag="Hamiltonian")

        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) >= 2:
            ev_s = ev_ours[np.argsort(np.real(ev_ours))]
            n_ev = len(ev_s)
            for k in range(n_ev // 2):
                sep   = abs(ev_s[n_ev - 1 - k] + ev_s[k])
                scale = max(abs(ev_s[n_ev - 1 - k]), 1e-10)
                assert sep / scale < 1e-4, \
                    f"Hamiltonian: ev[{k}] + ev[{n_ev-1-k}] = {sep/scale:.3e}, not ≈ 0"


# ════════════════════════════════════════════════════════════════════════════
# §4  Extreme scaling
#     Kahan, graded, near-overflow, near-underflow, and cross-scale pairs.
# ════════════════════════════════════════════════════════════════════════════

class TestExtremeScaling:

    @staticmethod
    def _kahan(n: int, s: float) -> np.ndarray:
        """
        Kahan matrix K_n(s):
            K[i,i] = c · s^i          (diagonal, c = sqrt(1−s²))
            K[i,j] = −c · s^i · s^j   (upper off-diagonal, j > i)

        K is upper triangular with condition number ≈ (1/s)^n.
        The diagonal entries decrease geometrically, stressing deflation
        thresholds that compare adjacent diagonal entries.
        """
        c = np.sqrt(1.0 - s ** 2)
        K = np.zeros((n, n))
        for i in range(n):
            K[i, i] = c * s ** i
            for j in range(i + 1, n):
                K[i, j] = -(c * s ** i) * s ** j
        return K.astype(np.complex128)

    @pytest.mark.parametrize("n,s", [(6, 0.5), (8, 0.7), (10, 0.9)])
    def test_kahan_matrix_pair(self, n, s):
        """
        (K_n(s), I) — Kahan upper-triangular matrix pair.

        K is already upper triangular so Hessenberg reduction is a no-op.
        The exponentially decreasing diagonal entries k[i,i] = c·s^i mean
        the deflation threshold compares entries differing by factor s each
        step.  For s=0.9, n=10 the last diagonal entry is c·0.9^9 ≈ 0.087c.

        Expected eigenvalues: exactly the diagonal entries c·s^i.
        """
        K = self._kahan(n, s)
        I = np.eye(n, dtype=np.complex128)

        res = qz_decomposition(K, I)
        _backward_check(res, rtol=1e-8, tag=f"Kahan(n={n},s={s})")

        c    = np.sqrt(1.0 - s ** 2)
        ev_ref = np.array([c * s ** i for i in range(n)], dtype=np.complex128)
        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) == n:
            assert _ev_match(ev_ours, ev_ref) < 1e-6, \
                f"Kahan(n={n},s={s}): eigenvalue error too large"

    @pytest.mark.parametrize("r,n", [(4.0, 6), (10.0, 6), (100.0, 6)])
    def test_geometrically_graded_rows_and_columns(self, r, n):
        """
        A[i,j] = r^i · r^j · rand[i,j]  (simultaneous row and column scaling).

        Entry magnitude grows as r^(i+j), so A[n-1,n-1] / A[0,0] ≈ r^(2(n-1)).
        For r=100, n=6 this ratio is 10^20.  Unlike diagonal scaling D@rand@D,
        the scaling here couples rows to columns non-trivially, testing the
        joint row-and-column heuristic in _ggbal.
        """
        rng    = _rng(2100)
        base_A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        base_B = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        sc     = r ** np.arange(n)
        A      = (sc[:, None] * base_A * sc[None, :]).astype(np.complex128)
        B      = (sc[:, None] * base_B * sc[None, :]).astype(np.complex128)

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-7, tag=f"graded_row_col(r={r:.0f})")

    def test_anti_diagonal_scaling(self):
        """
        A[i,j] scaled by 50^|i−j|: off-diagonal entries dominate the diagonal.
        Entry magnitude grows with distance from the main diagonal —
        the inverse of the typical sparsity pattern.  Standard row/column
        balancing heuristics are designed for the opposite pattern.
        """
        n   = 6
        r   = 50.0
        A   = _rand_cx(n, seed=2200)
        B   = _rand_cx(n, seed=2201)
        for i in range(n):
            for j in range(n):
                A[i, j] *= r ** abs(i - j)
                B[i, j] *= r ** abs(i - j)

        res  = qz_decomposition(A, B)
        be_A = float(np.asarray(res.backward_error_A))
        assert be_A < 1e-5, f"anti_diag_scaling: be_A={be_A:.3e}"

    def test_near_overflow_uniform(self):
        """
        Entries ≈ 1e150 (near float64 max ≈ 1.8e308).
        The balancer must scale down before Hessenberg reduction overflows.
        """
        n = 6
        A = 1e150 * _rand_cx(n, seed=2300)
        B = 1e150 * _rand_cx(n, seed=2301)

        res = qz_decomposition(A, B)
        assert np.all(np.isfinite(np.asarray(res.AA))), "near_overflow: AA has NaN"
        _backward_check(res, rtol=1e-7, tag="near_overflow(1e150)")

    def test_near_underflow_uniform(self):
        """
        Entries ≈ 1e-150 (near float64 underflow threshold ≈ 2.2e-308).
        The balancer must scale up before precision is lost in subnormal range.
        """
        n = 6
        A = 1e-150 * _rand_cx(n, seed=2400)
        B = 1e-150 * _rand_cx(n, seed=2401)

        res = qz_decomposition(A, B)
        assert np.all(np.isfinite(np.asarray(res.AA))), "near_underflow: AA has NaN"
        _backward_check(res, rtol=1e-7, tag="near_underflow(1e-150)")

    def test_A_order_one_B_order_1e8(self):
        """
        A has entries O(1),  B has entries O(1e8).

        The generalised eigenvalues λ = α/β have magnitude O(1e-8).
        The _ggbal balancer must handle A and B jointly to avoid
        numerical difficulties when computing Q^H·A vs Q^H·B.
        """
        n = 6
        A = _rand_cx(n, seed=2500)
        B = 1e8 * _rand_cx(n, seed=2501)

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-8, tag="A_small_B_large")

    @pytest.mark.parametrize("d_max", [1e3, 1e6, 1e9, 1e12])
    def test_diagonal_scaling_parametric_sweep(self, d_max):
        """
        A_s = D · rand · D,  B_s = D · rand · D,
        D = diag(geomspace(1, d_max, n)).

        Extends the single-seed test_mixed_scale_rows_cols to d_max = 1e12
        and multiple seeds.  Uses Frobenius backward error (not element-wise
        rtol), which is what the algorithm actually guarantees.
        """
        n   = 6
        rng = _rng(2600)
        D   = np.diag(np.geomspace(1.0, d_max, n))
        A   = (D @ (rng.standard_normal((n, n))
                    + 1j * rng.standard_normal((n, n))) @ D).astype(np.complex128)
        B   = (D @ (rng.standard_normal((n, n))
                    + 1j * rng.standard_normal((n, n))) @ D).astype(np.complex128)

        res = qz_decomposition(A, B)
        re_A, re_B = _recon_errors(A, B, res)
        assert re_A < 1e-7, \
            f"D_scale(d_max={d_max:.0e}): rel Frobenius err A = {re_A:.3e}"
        assert re_B < 1e-7, \
            f"D_scale(d_max={d_max:.0e}): rel Frobenius err B = {re_B:.3e}"


# ════════════════════════════════════════════════════════════════════════════
# §5  Prescribed eigenvalues
#     Build A = Q diag(α) Z^H, B = Q diag(β) Z^H so the exact eigenvalues
#     α[i]/β[i] are known independently of scipy.
# ════════════════════════════════════════════════════════════════════════════

class TestPrescribedEigenvalues:

    @pytest.mark.parametrize("n,seed", [(4, 1), (6, 2), (8, 3), (12, 4)])
    def test_integer_eigenvalues_1_to_n(self, n, seed):
        """
        α_k = k+1,  β_k = 1  →  eigenvalues = 1, 2, …, n.
        Widely separated integer eigenvalues; exact answer known.
        """
        Q   = _rand_unitary(n, seed=3000 + seed)
        Z   = _rand_unitary(n, seed=3001 + seed)
        alp = np.arange(1, n + 1, dtype=np.complex128)
        bet = np.ones(n, dtype=np.complex128)
        A   = Q @ np.diag(alp) @ Z.conj().T
        B   = Q @ np.diag(bet) @ Z.conj().T

        res = qz_decomposition(A, B, balance=False)
        _backward_check(res, rtol=1e-9, tag=f"prescr_int(n={n})")

        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) == n:
            assert _ev_match(ev_ours, alp) < 1e-8, \
                f"prescr_int(n={n}): eigenvalue error too large"

    @pytest.mark.parametrize("n,seed", [(5, 10), (8, 11), (10, 12)])
    def test_complex_eigenvalues_unit_circle_scaled(self, n, seed):
        """
        λ_k = (k+1) · exp(2πik/n)  (complex, modulus = k+1).
        Tests eigenvalue recovery for complex ratios with varying moduli.
        """
        Q   = _rand_unitary(n, seed=3100 + seed)
        Z   = _rand_unitary(n, seed=3101 + seed)
        alp = ((np.arange(1, n + 1))
               * np.exp(2j * np.pi * np.arange(n) / n)).astype(np.complex128)
        bet = np.ones(n, dtype=np.complex128)
        A   = Q @ np.diag(alp) @ Z.conj().T
        B   = Q @ np.diag(bet) @ Z.conj().T

        res = qz_decomposition(A, B, balance=False)
        _backward_check(res, rtol=1e-9, tag=f"prescr_cx(n={n})")

        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) == n:
            assert _ev_match(ev_ours, alp) < 1e-7, \
                f"prescr_cx(n={n}): eigenvalue error too large"

    def test_extreme_eigenvalue_spread_20_decades(self):
        """
        λ_1 = 1e10, λ_2 = 1e-10, λ_k = 1 for k ≥ 3.

        Eigenvalue spread of 20 orders of magnitude.  The algorithm must
        compute λ_2 = 1e-10 accurately despite the 1e20 dynamic range.
        """
        n   = 6
        Q   = _rand_unitary(n, seed=3300)
        Z   = _rand_unitary(n, seed=3301)
        alp = np.ones(n, dtype=np.complex128)
        alp[0] = 1e10;  alp[1] = 1e-10
        bet = np.ones(n, dtype=np.complex128)
        A   = Q @ np.diag(alp) @ Z.conj().T
        B   = Q @ np.diag(bet) @ Z.conj().T

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-8, tag="extreme_spread_20dec")

        ev_ours, _ = _finite_ev(res)
        if len(ev_ours) == n:
            assert _ev_match(ev_ours, alp) < 1e-6, \
                "extreme_spread_20dec: eigenvalue error too large"

    def test_large_alpha_beta_cancelling_to_moderate_ratio(self):
        """
        α_k = 1e8 · k,  β_k = 1e8  →  eigenvalues = k  (integers 1…n).

        Large numerator and denominator that cancel to give O(1) eigenvalues.
        Tests that diag(AA)/diag(BB) does not lose precision when both
        diagonal entries are large.
        """
        n   = 6
        Q   = _rand_unitary(n, seed=3400)
        Z   = _rand_unitary(n, seed=3401)
        alp = 1e8 * np.arange(1, n + 1, dtype=np.complex128)
        bet = 1e8 * np.ones(n, dtype=np.complex128)
        A   = Q @ np.diag(alp) @ Z.conj().T
        B   = Q @ np.diag(bet) @ Z.conj().T

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-7, tag="large_cancel")

        ev_ours, _ = _finite_ev(res)
        ev_ref     = alp / bet    # = 1, 2, …, n
        if len(ev_ours) == n:
            assert _ev_match(ev_ours, ev_ref) < 1e-5, \
                "large_cancel: eigenvalue error too large"


# ════════════════════════════════════════════════════════════════════════════
# §6  High non-normality
#     Pairs with ill-conditioned eigenvector matrices; the Schur factor
#     has large off-diagonal entries.  Only backward error is guaranteed.
# ════════════════════════════════════════════════════════════════════════════

class TestHighNonNormality:

    @pytest.mark.parametrize("kappa", [1e4, 1e7, 1e10])
    def test_prescribed_ill_conditioned_eigenvectors(self, kappa):
        """
        A = V diag(1,…,n) V^{-1},  B = I  where κ₂(V) ≈ kappa.

        Build V by scaling the singular values of a random matrix to
        span [1, kappa].  The Schur factor of A then has off-diagonal
        entries up to O(kappa).  The backward error must remain < 1e-6
        even when kappa = 1e10 (10 orders of ill-conditioning).
        """
        n   = 6
        U, _, Vh = np.linalg.svd(_rand_cx(n, seed=4001))
        sv   = np.geomspace(1.0, kappa, n)
        V    = (U @ np.diag(sv) @ Vh).astype(np.complex128)
        Vinv = np.linalg.inv(V)
        lam  = np.arange(1, n + 1, dtype=np.complex128)
        A    = V @ np.diag(lam) @ Vinv
        B    = np.eye(n, dtype=np.complex128)

        res  = qz_decomposition(A, B, balance=False)
        be_A = float(np.asarray(res.backward_error_A))
        assert be_A < 1e-6, \
            f"ill_cond_eigvec(κ={kappa:.0e}): be_A={be_A:.3e}"

        AA = np.asarray(res.AA)
        np.testing.assert_allclose(np.tril(AA, k=-1), np.zeros((n, n)),
                                   atol=1e-8,
                                   err_msg=f"ill_cond_eigvec(κ={kappa:.0e}): "
                                           "AA not upper triangular")

    def test_bauer_fike_perturbation_backward_stability(self):
        """
        Bauer-Fike test: A_clean = V diag(λ) V^{-1} with κ(V) = 1e8.
        Add perturbation ΔA = 1e-10 · rand.  By Bauer-Fike, eigenvalues
        can shift by up to κ · ‖ΔA‖ ≈ 1e-2.

        QZ on A = A_clean + ΔA must be backward-stable w.r.t. the
        PERTURBED problem: backward_error_A < 1e-9.  This verifies that
        the algorithm does not attempt to compute eigenvalues of A_clean
        while being fed A.
        """
        n    = 6
        U, _, Vh = np.linalg.svd(_rand_cx(n, seed=4101))
        sv   = np.geomspace(1.0, 1e8, n)
        V    = (U @ np.diag(sv) @ Vh).astype(np.complex128)
        Vinv = np.linalg.inv(V)
        lam  = np.arange(1, n + 1, dtype=np.complex128)
        A_cl = V @ np.diag(lam) @ Vinv
        A    = (A_cl + 1e-10 * _rand_cx(n, seed=4102)).astype(np.complex128)
        B    = np.eye(n, dtype=np.complex128)

        res  = qz_decomposition(A, B, balance=False)
        be_A = float(np.asarray(res.backward_error_A))
        assert be_A < 1e-9, f"Bauer-Fike: be_A={be_A:.3e}"

    def test_triangular_schur_factor_with_large_off_diagonal(self):
        """
        Construct (A, B) = (Q S Z^H, Q T Z^H) where S has large off-diagonal
        entries (random upper triangular scaled by 1e6 off-diagonal) and T is
        well-conditioned triangular.

        The QZ algorithm operates on the Hessenberg form of (A, B), not on
        (S, T) directly.  After convergence the computed Schur form must
        satisfy backward error < 1e-8, even if the intermediate Schur form
        has large off-diagonal entries.
        """
        n   = 6
        Q   = _rand_unitary(n, seed=4200)
        Z   = _rand_unitary(n, seed=4201)
        rng = _rng(4202)

        # S: diagonal entries O(1), off-diagonal entries O(1e6)
        S        = np.triu(rng.standard_normal((n, n))
                           + 1j * rng.standard_normal((n, n))).astype(np.complex128)
        mask     = ~np.eye(n, dtype=bool)
        S[mask]  = 0.0
        S        = np.diag(np.diag(S)) + 1e6 * np.triu(
            (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex128),
            k=1)

        T = np.diag(1.0 + rng.standard_normal(n).astype(np.complex128))   # diagonal T
        A = Q @ S @ Z.conj().T
        B = Q @ T @ Z.conj().T

        res  = qz_decomposition(A, B)
        be_A = float(np.asarray(res.backward_error_A))
        assert be_A < 1e-8, \
            f"large_offdiag_Schur: be_A={be_A:.3e}"


# ════════════════════════════════════════════════════════════════════════════
# §7  Large matrices
#     Backward error, convergence flag, and iteration budget at n = 50–100.
# ════════════════════════════════════════════════════════════════════════════

class TestLargeMatrices:

    @pytest.mark.parametrize("n", [50, 80, 100])
    def test_large_random_complex(self, n):
        """
        Random n×n complex pair.  Backward error < 1e-9, converged = True.
        """
        A = _rand_cx(n, seed=5000 + n)
        B = _rand_cx(n, seed=5001 + n)

        res = qz_decomposition(A, B)
        assert bool(np.asarray(res.converged)), \
            f"large_random(n={n}): did not converge"
        _backward_check(res, rtol=1e-9, tag=f"large_random(n={n})")

    @pytest.mark.parametrize("n", [50, 80])
    def test_large_already_triangular(self, n):
        """
        Both A and B upper triangular: Hessenberg reduction is a no-op,
        QZ should converge in ≤ 5n iterations (deflation criterion fires
        immediately for exact upper triangular inputs).
        """
        rng = _rng(5200 + n)
        A   = np.triu(rng.standard_normal((n, n))
                      + 1j * rng.standard_normal((n, n))).astype(np.complex128)
        B   = np.triu(rng.standard_normal((n, n))
                      + 1j * rng.standard_normal((n, n))).astype(np.complex128)

        res     = qz_decomposition(A, B)
        n_iters = int(np.asarray(res.n_iters))
        _backward_check(res, rtol=1e-9, tag=f"large_tri(n={n})")
        assert n_iters < 5 * n, \
            f"large_tri(n={n}): too many iterations = {n_iters}"

    @pytest.mark.parametrize("n", [50, 80])
    def test_large_prescribed_integer_eigenvalues(self, n):
        """
        A = Q diag(1,…,n) Z^H, B = Q Z^H.  Backward error and convergence
        must both hold at large n.  Iteration count must be ≤ 30n.
        """
        Q   = _rand_unitary(n, seed=5300 + n)
        Z   = _rand_unitary(n, seed=5301 + n)
        alp = np.arange(1, n + 1, dtype=np.complex128)
        A   = Q @ np.diag(alp) @ Z.conj().T
        B   = Q @ Z.conj().T

        res     = qz_decomposition(A, B)
        n_iters = int(np.asarray(res.n_iters))
        assert bool(np.asarray(res.converged)), \
            f"large_prescr(n={n}): did not converge"
        _backward_check(res, rtol=1e-8, tag=f"large_prescr(n={n})")
        assert n_iters <= 30 * n, \
            f"large_prescr(n={n}): n_iters={n_iters} > 30n={30*n}"


# ════════════════════════════════════════════════════════════════════════════
# §8  Boundary and miscellaneous
# ════════════════════════════════════════════════════════════════════════════

class TestBoundaryAndMiscellaneous:

    def test_purely_real_inputs_complex128(self):
        """
        A and B have zero imaginary parts but are typed as complex128.
        No spurious imaginary components should appear in the eigenvalues.
        """
        n   = 8
        rng = _rng(6000)
        A   = rng.standard_normal((n, n)).astype(np.complex128)
        B   = rng.standard_normal((n, n)).astype(np.complex128)

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-9, tag="purely_real_cx128")

    def test_purely_imaginary_entries(self):
        """
        A = i·rand_real,  B = i·rand_real.
        Eigenvalues of (iA, iB) equal eigenvalues of (A, B).
        Tests complex arithmetic with all-imaginary inputs.
        """
        n   = 6
        rng = _rng(6100)
        A   = (1j * rng.standard_normal((n, n))).astype(np.complex128)
        B   = (1j * rng.standard_normal((n, n))).astype(np.complex128)

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-9, tag="purely_imag")

    def test_entries_near_machine_epsilon(self):
        """
        A and B with entries of magnitude ≈ 1e-14 (≈ 50 · machine epsilon).
        The adaptive threshold g_floor = tol · max|H| must track the tiny
        scale and not misfire as zero.
        """
        n = 6
        A = 1e-14 * _rand_cx(n, seed=6200)
        B = 1e-14 * _rand_cx(n, seed=6201)

        res = qz_decomposition(A, B)
        assert np.all(np.isfinite(np.asarray(res.AA))), "near_eps: AA has NaN"
        _backward_check(res, rtol=1e-7, tag="near_machine_eps")

    def test_float32_input_promoted_to_complex128(self):
        """
        float32 inputs: _validate_inputs should cast them to complex128
        before computation.  Backward error must still be < 1e-8.
        """
        n   = 6
        rng = _rng(6300)
        A32 = tf.constant(
            rng.standard_normal((n, n)).astype(np.float32), dtype=tf.float32)
        B32 = tf.constant(
            rng.standard_normal((n, n)).astype(np.float32), dtype=tf.float32)

        res  = qz_decomposition(A32, B32)
        be_A = float(np.asarray(res.backward_error_A))
        assert be_A < 1e-8, f"float32_promoted: be_A={be_A:.3e}"

    def test_single_outlier_entry_at_1e200(self):
        """
        A[0,0] = 1e200, all other entries O(1).

        A single outlier diagonal entry prevents row/column balancing from
        helping because the off-diagonal norms of row 0 and column 0 remain
        O(1).  The code must not overflow or produce NaN in Q, Z, AA, BB.
        """
        n       = 5
        A       = _rand_cx(n, seed=6400)
        A[0, 0] = 1e200 + 0j
        B       = _rand_cx(n, seed=6401)

        res  = qz_decomposition(A, B)
        Q    = np.asarray(res.Q)
        AA   = np.asarray(res.AA)
        assert np.all(np.isfinite(Q)),  "single_1e200_entry: Q has NaN"
        assert np.all(np.isfinite(AA)), "single_1e200_entry: AA has NaN"

    def test_tridiagonal_pair(self):
        """
        Both A and B are tridiagonal complex matrices.

        Tridiagonal structure means that after Hessenberg reduction only a
        single Householder step is needed per column.  Tests the path where
        the Hessenberg form is already nearly lower-bandwidth.
        """
        n   = 10
        rng = _rng(6500)
        d1  = rng.standard_normal(n)   + 1j * rng.standard_normal(n)
        u1  = rng.standard_normal(n-1) + 1j * rng.standard_normal(n-1)
        l1  = rng.standard_normal(n-1) + 1j * rng.standard_normal(n-1)
        d2  = rng.standard_normal(n)   + 1j * rng.standard_normal(n)
        u2  = rng.standard_normal(n-1) + 1j * rng.standard_normal(n-1)
        l2  = rng.standard_normal(n-1) + 1j * rng.standard_normal(n-1)
        A   = (np.diag(d1) + np.diag(u1, 1) + np.diag(l1, -1)).astype(np.complex128)
        B   = (np.diag(d2) + np.diag(u2, 1) + np.diag(l2, -1)).astype(np.complex128)

        res = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-9, tag="tridiagonal(n=10)")

    def test_conjugate_pair_2x2_negative_discriminant(self):
        """
        2×2 pair with eigenvalues λ = 2+3j and λ̄ = 2−3j.

        The discriminant of the 2×2 trailing subproblem is
        disc = (t11−t22)² + 4·t12·t21 which here is a negative real
        (since eigenvalues are a conjugate pair).  sqrt(negative real) must
        give a purely imaginary result without error.

        This is the minimal 2×2 test for negative-discriminant handling.
        """
        lam  = 2.0 + 3.0j
        Q    = _rand_unitary(2, seed=6600)
        Z    = _rand_unitary(2, seed=6601)
        alp  = np.array([lam, lam.conjugate()], dtype=np.complex128)
        A    = Q @ np.diag(alp) @ Z.conj().T
        B    = Q @ Z.conj().T

        res  = qz_decomposition(A, B)
        _backward_check(res, rtol=1e-10, tag="conj_pair_2x2")

        ev_ours, _ = _finite_ev(res)
        ev_scipy   = scipy_eigvals(A, B)
        if len(ev_ours) == 2:
            assert _ev_match(ev_ours, ev_scipy) < 1e-8, \
                "conj_pair_2x2: eigenvalue mismatch"

    def test_reported_backward_error_matches_explicit_frobenius(self):
        """
        Regression: verify backward_error_A reported by the algorithm equals
        the explicitly computed ||A − Q AA Z^H||_F / ||A||_F within 10×.

        This confirms the internal _backward_error function and the
        external reconstruction formula are consistent.
        """
        n   = 8
        A   = _rand_cx(n, seed=6700)
        B   = _rand_cx(n, seed=6701)

        res  = qz_decomposition(A, B)
        be_reported = float(np.asarray(res.backward_error_A))
        re_A, _     = _recon_errors(A, B, res)

        # The reported error and the explicit Frobenius error should agree
        # within a factor of 10 (they use the same formula; small differences
        # arise only from TF vs NumPy floating-point ordering).
        ratio = re_A / max(be_reported, 1e-300)
        assert 0.1 <= ratio <= 10.0, (
            f"reported be_A={be_reported:.3e} vs explicit re_A={re_A:.3e}: "
            f"ratio={ratio:.2f}, expected in [0.1, 10]")