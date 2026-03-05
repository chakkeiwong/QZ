# test_qz_industrial.py
"""
test_qz_industrial.py
=====================
Test suite for the QZ decomposition implemented in qz_industrial.py.

Run with:
    pytest test_qz_industrial.py -v
"""
import pytest
import numpy as np
import tensorflow as tf

from qz_industrial import qz_decomposition, _ggbal, CDTYPE, FDTYPE

# ── helpers ───────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(42)


def rand_cx(n, rng=None, seed=None):
    """
    Random n×n complex128 matrix.

    Parameters
    ----------
    n    : int
    rng  : numpy Generator, optional — if provided, used directly
    seed : int, optional  — if provided (and rng is None), creates a new
           Generator with that seed (isolated from the global RNG)

    When neither rng nor seed is given the module-level RNG is used so that
    tests without explicit seeds remain deterministic in sequence.
    """
    if rng is None:
        rng = np.random.default_rng(seed) if seed is not None else RNG
    return rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))


def unpack(res):
    """
    Unpack a QZResult into plain NumPy/Python scalars.

    QZResult field order: Q, Z, AA, BB, converged, n_iters,
                          backward_error_A, backward_error_B.

    The local names Q, Z, S, T map to:
        Q → left  factor   (result.Q)
        Z → right factor   (result.Z)
        S → Schur form of A (result.AA)
        T → Schur form of B (result.BB)

    so that  Q @ S @ Z.conj().T ≈ A  and  Q @ T @ Z.conj().T ≈ B.
    """
    Q, Z, S, T, converged, n_iters, be_A, be_B = res
    return (
        np.asarray(Q),
        np.asarray(Z),
        np.asarray(S),
        np.asarray(T),
        bool(np.asarray(converged)),
        int(np.asarray(n_iters)),
        float(np.asarray(be_A)),
        float(np.asarray(be_B)),
    )


SMALL = [1, 2, 3, 5, 8]


# ═════════════════════════════════════════════════════════════════════════════
# 1.  Return-value contract
# ═════════════════════════════════════════════════════════════════════════════

class TestReturnContract:

    @pytest.mark.parametrize("n", SMALL)
    def test_returns_eight_elements(self, n):
        res = qz_decomposition(rand_cx(n), rand_cx(n))
        assert len(res) == 8, "Expected (Q, Z, AA, BB, converged, n_iters, be_A, be_B)"

    @pytest.mark.parametrize("n", SMALL)
    def test_shapes(self, n):
        A, B = rand_cx(n), rand_cx(n)
        Q, Z, S, T, *_ = unpack(qz_decomposition(A, B))
        for name, M in [("Q", Q), ("Z", Z), ("S", S), ("T", T)]:
            assert M.shape == (n, n), f"{name} has wrong shape {M.shape}"

    @pytest.mark.parametrize("n", SMALL)
    def test_dtypes_complex(self, n):
        Q, Z, S, T, *_ = unpack(qz_decomposition(rand_cx(n), rand_cx(n)))
        for name, M in [("Q", Q), ("Z", Z), ("S", S), ("T", T)]:
            assert np.iscomplexobj(M), f"{name} should be complex"

    @pytest.mark.parametrize("n", SMALL)
    def test_n_iters_non_negative(self, n):
        result = unpack(qz_decomposition(rand_cx(n), rand_cx(n)))
        assert result[5] >= 0     # index 5 = n_iters

    @pytest.mark.parametrize("n", SMALL)
    def test_backward_errors_non_negative(self, n):
        result = unpack(qz_decomposition(rand_cx(n), rand_cx(n)))
        be_A, be_B = result[6], result[7]
        assert be_A >= 0.0 and be_B >= 0.0


# ═════════════════════════════════════════════════════════════════════════════
# 2.  Mathematical correctness — backward error
# ═════════════════════════════════════════════════════════════════════════════

class TestBackwardError:

    @pytest.mark.parametrize("n", [3, 5, 8, 12, 20, 40])
    def test_random_backward_error(self, n):
        """Reported backward errors must be < 1e-10."""
        A, B = rand_cx(n), rand_cx(n)
        Q, Z, S, T, converged, n_iters, be_A, be_B = unpack(qz_decomposition(A, B))
        assert be_A < 1e-10, f"be_A={be_A:.3e} for n={n}"
        assert be_B < 1e-10, f"be_B={be_B:.3e} for n={n}"

    @pytest.mark.parametrize("n", [3, 5, 8, 12, 20, 40])
    def test_explicit_reconstruction_A(self, n):
        """Q @ S @ Z^H ≈ A element-wise."""
        A, B = rand_cx(n), rand_cx(n)
        Q, Z, S, T, *_ = unpack(qz_decomposition(A, B))
        np.testing.assert_allclose(Q @ S @ Z.conj().T, A, atol=1e-10,
                                   err_msg=f"A reconstruction failed for n={n}")

    @pytest.mark.parametrize("n", [3, 5, 8, 12, 20, 40])
    def test_explicit_reconstruction_B(self, n):
        """Q @ T @ Z^H ≈ B element-wise."""
        A, B = rand_cx(n), rand_cx(n)
        Q, Z, S, T, *_ = unpack(qz_decomposition(A, B))
        np.testing.assert_allclose(Q @ T @ Z.conj().T, B, atol=1e-10,
                                   err_msg=f"B reconstruction failed for n={n}")


# ═════════════════════════════════════════════════════════════════════════════
# 3.  Unitarity of Q and Z
# ═════════════════════════════════════════════════════════════════════════════

class TestUnitarity:

    @pytest.mark.parametrize("n", [3, 5, 8, 12, 20, 40])
    def test_Q_unitary_left(self, n):
        Q, *_ = unpack(qz_decomposition(rand_cx(n), rand_cx(n), balance=False))
        np.testing.assert_allclose(Q @ Q.conj().T, np.eye(n), atol=1e-10,
                                   err_msg=f"Q Q^H ≠ I for n={n}")

    @pytest.mark.parametrize("n", [3, 5, 8, 12, 20, 40])
    def test_Q_unitary_right(self, n):
        Q, *_ = unpack(qz_decomposition(rand_cx(n), rand_cx(n), balance=False))
        np.testing.assert_allclose(Q.conj().T @ Q, np.eye(n), atol=1e-10,
                                   err_msg=f"Q^H Q ≠ I for n={n}")

    @pytest.mark.parametrize("n", [3, 5, 8, 12, 20, 40])
    def test_Z_unitary_left(self, n):
        _, Z, *_ = unpack(qz_decomposition(rand_cx(n), rand_cx(n), balance=False))
        np.testing.assert_allclose(Z @ Z.conj().T, np.eye(n), atol=1e-10,
                                   err_msg=f"Z Z^H ≠ I for n={n}")

    @pytest.mark.parametrize("n", [3, 5, 8, 12, 20, 40])
    def test_Z_unitary_right(self, n):
        _, Z, *_ = unpack(qz_decomposition(rand_cx(n), rand_cx(n), balance=False))
        np.testing.assert_allclose(Z.conj().T @ Z, np.eye(n), atol=1e-10,
                                   err_msg=f"Z^H Z ≠ I for n={n}")


# ═════════════════════════════════════════════════════════════════════════════
# 4.  Upper-triangularity of S and T
# ═════════════════════════════════════════════════════════════════════════════

class TestTriangularity:

    @pytest.mark.parametrize("n", [3, 5, 8, 12])
    def test_T_upper_triangular(self, n):
        _, _, _, T, *_ = unpack(qz_decomposition(rand_cx(n), rand_cx(n)))
        np.testing.assert_allclose(np.tril(T, k=-1), np.zeros((n, n)), atol=1e-10,
                                   err_msg=f"T not upper triangular for n={n}")

    @pytest.mark.parametrize("n", [3, 5, 8, 12])
    def test_S_upper_triangular(self, n):
        _, _, S, _, *_ = unpack(qz_decomposition(rand_cx(n), rand_cx(n)))
        np.testing.assert_allclose(np.tril(S, k=-1), np.zeros((n, n)), atol=1e-10,
                                   err_msg=f"S not upper triangular for n={n}")


# ═════════════════════════════════════════════════════════════════════════════
# 5.  Special / structured inputs
# ═════════════════════════════════════════════════════════════════════════════

class TestSpecialInputs:

    def test_identity_pair(self):
        n = 4
        I = np.eye(n, dtype=np.complex128)
        Q, Z, S, T, *_ = unpack(qz_decomposition(I, I))
        np.testing.assert_allclose(Q @ S @ Z.conj().T, I, atol=1e-10)
        np.testing.assert_allclose(Q @ T @ Z.conj().T, I, atol=1e-10)

    def test_diagonal_pair(self):
        n = 5
        d_A = np.diag((1 + 2j) * np.arange(1, n + 1, dtype=np.complex128))
        d_B = np.diag((3 - 1j) * np.arange(1, n + 1, dtype=np.complex128))
        Q, Z, S, T, *_ = unpack(qz_decomposition(d_A, d_B))
        np.testing.assert_allclose(Q @ S @ Z.conj().T, d_A, atol=1e-9)
        np.testing.assert_allclose(Q @ T @ Z.conj().T, d_B, atol=1e-9)

    def test_already_triangular_pair(self):
        n = 6
        A = np.triu(rand_cx(n))
        B = np.triu(rand_cx(n))
        Q, Z, S, T, *_ = unpack(qz_decomposition(A, B))
        np.testing.assert_allclose(Q @ S @ Z.conj().T, A, atol=1e-10)
        np.testing.assert_allclose(Q @ T @ Z.conj().T, B, atol=1e-10)

    def test_scalar_n1(self):
        A = np.array([[3 + 2j]])
        B = np.array([[1 - 1j]])
        Q, Z, S, T, converged, n_iters, be_A, be_B = unpack(qz_decomposition(A, B))
        assert Q.shape == (1, 1)
        np.testing.assert_allclose(Q @ S @ Z.conj().T, A, atol=1e-14)
        np.testing.assert_allclose(Q @ T @ Z.conj().T, B, atol=1e-14)

    def test_2x2(self):
        A, B = rand_cx(2), rand_cx(2)
        Q, Z, S, T, *_ = unpack(qz_decomposition(A, B))
        np.testing.assert_allclose(Q @ S @ Z.conj().T, A, atol=1e-10)
        np.testing.assert_allclose(Q @ T @ Z.conj().T, B, atol=1e-10)

    def test_pure_real_inputs(self):
        """Real-valued complex128 inputs should be accepted correctly."""
        n = 5
        A = RNG.standard_normal((n, n)).astype(np.complex128)
        B = RNG.standard_normal((n, n)).astype(np.complex128)
        Q, Z, S, T, *_ = unpack(qz_decomposition(A, B))
        np.testing.assert_allclose(Q @ S @ Z.conj().T, A, atol=1e-10)


# ═════════════════════════════════════════════════════════════════════════════
# 6.  Badly-scaled inputs (stress-tests _ggbal)
# ═════════════════════════════════════════════════════════════════════════════

class TestScaling:

    @pytest.mark.parametrize("scale", [1e-8, 1e8])
    def test_uniformly_scaled(self, scale):
        n = 6
        A = scale * rand_cx(n)
        B = scale * rand_cx(n)
        Q, Z, S, T, *_ = unpack(qz_decomposition(A, B))
        np.testing.assert_allclose(Q @ S @ Z.conj().T, A, atol=scale * 1e-10)
        np.testing.assert_allclose(Q @ T @ Z.conj().T, B, atol=scale * 1e-10)

    def test_mixed_scale_rows_cols(self):
        """
        D-scaled input: D = diag([1e-6, 1e-3, 1, 1e3, 1e6, 1e9]).

        CORRECT QUALITY METRIC — backward error (not element-wise rtol):
        ─────────────────────────────────────────────────────────────────
        When balance=True, qz_decomposition returns a LAPACK-style
        non-unitary factorization:
            Q_ret = diag(lscale_inv) @ Q_bal   (non-unitary)
            Z_ret = diag(rscale_inv) @ Z_bal   (non-unitary)
            S     = AA_bal                      (balanced Schur form, O(1) diag)

        Algebraically, Q_ret @ S @ Z_ret^H = A_orig exactly.  Numerically,
        the reconstruction Q_ret @ S @ Z_ret^H computed in double precision
        MUST give a small backward error:

            ||A_s − Q @ S @ Z^H||_F / ||A_s||_F  < 1e-8

        This is what LAPACK guarantees for its QZ routines and is the correct
        standard for a non-unitary factorization.

        WHY element-wise rtol is NOT appropriate here:
        ───────────────────────────────────────────────
        The balanced Schur form AA_bal can have large off-diagonal entries
        (magnitude M) when the eigenvectors of A_bal are ill-conditioned.
        Computing (Q_ret @ AA_bal @ Z_ret^H)[i,j] involves cancellation of
        terms O(lscale_inv[i] * M/n * rscale_inv[j]) to give A_s[i,j] =
        O(lscale_inv[i] * rscale_inv[j]).  For small A_s[i,j], the relative
        cancellation ratio M/n >> 1 causes element-wise relative errors >> eps,
        even when the backward error is near machine precision.

        The backward error test below is the correct and robust assertion.
        """
        n = 6
        # Fresh isolated seed — independent of global RNG state.
        rng = np.random.default_rng(2024)
        A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        B = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        D = np.diag([1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9])
        A_s, B_s = D @ A @ D, D @ B @ D

        Q, Z, S, T, *_ = unpack(qz_decomposition(A_s, B_s))

        # Backward-error check: ||A_s - Q@S@Z^H||_F / ||A_s||_F < 1e-8.
        # This is what LAPACK guarantees and what is numerically achievable
        # for the non-unitary LAPACK-style factorization with extreme scaling.
        norm_A_s = np.linalg.norm(A_s, 'fro')
        norm_B_s = np.linalg.norm(B_s, 'fro')

        err_A = np.linalg.norm(Q @ S @ Z.conj().T - A_s, 'fro')
        err_B = np.linalg.norm(Q @ T @ Z.conj().T - B_s, 'fro')

        rel_err_A = err_A / max(norm_A_s, 1.0)
        rel_err_B = err_B / max(norm_B_s, 1.0)

        assert rel_err_A < 1e-8, (
            f"Backward error for A too large: {rel_err_A:.3e}  "
            f"(||A_s||_F={norm_A_s:.3e}, ||res_A||_F={err_A:.3e})")
        assert rel_err_B < 1e-8, (
            f"Backward error for B too large: {rel_err_B:.3e}  "
            f"(||B_s||_F={norm_B_s:.3e}, ||res_B||_F={err_B:.3e})")


# ═════════════════════════════════════════════════════════════════════════════
# 7.  _ggbal unit tests
# ═════════════════════════════════════════════════════════════════════════════

class TestGgbal:

    @pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
    def test_returns_four_tensors(self, n):
        A = tf.constant(rand_cx(n), dtype=CDTYPE)
        B = tf.constant(rand_cx(n), dtype=CDTYPE)
        result = _ggbal(A, B)
        assert len(result) == 4, "Expected (A_bal, B_bal, lscale, rscale)"

    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    def test_output_shapes(self, n):
        A = tf.constant(rand_cx(n), dtype=CDTYPE)
        B = tf.constant(rand_cx(n), dtype=CDTYPE)
        A_bal, B_bal, lscale, rscale = _ggbal(A, B)
        assert tuple(A_bal.shape)  == (n, n)
        assert tuple(B_bal.shape)  == (n, n)
        assert tuple(lscale.shape) == (n,)
        assert tuple(rscale.shape) == (n,)

    @pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
    def test_lscale_rscale_powers_of_two(self, n):
        """Scaling factors must be exact powers of 2."""
        A = tf.constant(rand_cx(n), dtype=CDTYPE)
        B = tf.constant(rand_cx(n), dtype=CDTYPE)
        _, _, lscale, rscale = _ggbal(A, B)
        for name, s in [("lscale", np.asarray(lscale)), ("rscale", np.asarray(rscale))]:
            logs = np.log2(s)
            np.testing.assert_allclose(logs, np.round(logs), atol=1e-10,
                                       err_msg=f"{name} entries are not powers of 2")

    @pytest.mark.parametrize("n", [2, 3, 5])
    def test_similarity_preserved(self, n):
        """A = inv(D_L) @ A_bal @ inv(D_R)  (two-sided balancing invariant)."""
        A = tf.constant(rand_cx(n), dtype=CDTYPE)
        B = tf.constant(rand_cx(n), dtype=CDTYPE)
        A_bal, B_bal, lscale, rscale = _ggbal(A, B)
        DL    = np.diag(np.asarray(lscale))
        DR    = np.diag(np.asarray(rscale))
        A_rec = np.linalg.inv(DL) @ np.asarray(A_bal) @ np.linalg.inv(DR)
        np.testing.assert_allclose(A_rec, np.asarray(A), rtol=1e-10)

    def test_dtype_keyword_fix_no_typeerror(self):
        """Regression: tf.eye(n, dypte=FDTYPE) used to raise TypeError — must not."""
        for n in [3, 5, 8]:
            A = tf.constant(rand_cx(n), dtype=CDTYPE)
            B = tf.constant(rand_cx(n), dtype=CDTYPE)
            try:
                _ggbal(A, B)
            except TypeError as e:
                pytest.fail(f"_ggbal raised TypeError for n={n}: {e}")

    def test_identity_pair_unchanged(self):
        """Balancing (I, I) should leave both matrices as identity."""
        n = 4
        I = tf.eye(n, dtype=CDTYPE)
        A_bal, B_bal, lscale, rscale = _ggbal(I, I)
        np.testing.assert_allclose(np.asarray(A_bal), np.eye(n, dtype=np.complex128),
                                   atol=1e-12)
        np.testing.assert_allclose(np.asarray(B_bal), np.eye(n, dtype=np.complex128),
                                   atol=1e-12)


# ═════════════════════════════════════════════════════════════════════════════
# 8.  Generalised eigenvalue consistency
# ═════════════════════════════════════════════════════════════════════════════

class TestGeneralisedEigenvalues:

    @pytest.mark.parametrize("n", [3, 5, 8])
    def test_eigenvalues_match_scipy(self, n):
        """
        Generalised eigenvalues diag(S)/diag(T) must match scipy.linalg.eigvals(A,B)
        up to permutation.  Uses Hungarian matching to avoid sort-order fragility.
        Infinite eigenvalues (T_ii ≈ 0) are skipped.
        """
        from scipy.linalg import eigvals
        from scipy.optimize import linear_sum_assignment

        A, B = rand_cx(n), rand_cx(n)
        Q, Z, S, T, *_ = unpack(qz_decomposition(A, B))

        t_diag = np.diag(T)
        finite_mask = np.abs(t_diag) > 1e-12
        if not np.all(finite_mask):
            pytest.skip("Singular T diagonal — infinite generalised eigenvalue present")

        ev_ours  = np.diag(S)[finite_mask] / t_diag[finite_mask]
        ev_scipy = eigvals(A, B)
        ev_scipy = ev_scipy[np.isfinite(ev_scipy)]

        if len(ev_ours) != len(ev_scipy):
            pytest.skip("Eigenvalue count mismatch due to infinite eigenvalues")

        diff = np.abs(ev_ours[:, None] - ev_scipy[None, :])
        row_ind, col_ind = linear_sum_assignment(diff)
        max_err = diff[row_ind, col_ind].max()
        scale   = max(np.abs(ev_scipy).max(), 1.0)

        assert max_err / scale < 1e-6, \
            f"Eigenvalues differ (max rel. error={max_err/scale:.3e}) for n={n}"


# ═════════════════════════════════════════════════════════════════════════════
# 9.  Convergence flag and iteration count
# ═════════════════════════════════════════════════════════════════════════════

class TestConvergence:

    @pytest.mark.parametrize("n", [3, 5, 8, 12, 20])
    def test_converged_for_generic_input(self, n):
        result = unpack(qz_decomposition(rand_cx(n), rand_cx(n)))
        converged = result[4]
        assert converged, f"Algorithm did not converge for n={n}"

    @pytest.mark.parametrize("n", [3, 5, 8, 12, 20])
    def test_iteration_count_reasonable(self, n):
        """Iteration count should be well below 30n."""
        result  = unpack(qz_decomposition(rand_cx(n), rand_cx(n)))
        n_iters = result[5]
        assert n_iters <= 30 * n, \
            f"Unexpectedly many iterations ({n_iters}) for n={n}"