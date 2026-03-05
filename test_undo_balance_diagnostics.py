"""
test_undo_balance_diagnostics.py
================================
Minimal diagnostic tests that pinpoint the undo-balance bug in _qz_core.

Root cause:
  The current code does:  AA_new = R_L @ AA_bal @ diag(1/rscale)
  which computes:         Q_ret @ AA_new @ Z_bal^H
                        = C_L @ AA_bal @ diag(1/rscale) @ Z_bal^H   [WRONG]
  but we need:            C_L @ AA_bal @ Z_bal^H @ diag(1/rscale)   [CORRECT]

  diag(1/rscale) does NOT commute past Z_bal^H unless Z_bal is diagonal.

  The correct two-sided undo uses RQ decomposition on the right side:
    Y = Z_bal^H @ diag(1/rscale)  →  RQ: Y = R_Y @ Q_Y
    Z_ret = Q_Y^H   (unitary)
    AA_ret = R_L @ AA_bal @ R_Y  (upper triangular: product of 3 upper-triangular matrices)
"""

import numpy as np
import pytest
import tensorflow as tf

from qz_industrial import _ggbal, _qz_core, qz_decomposition, CDTYPE, FDTYPE

RNG = np.random.default_rng(123)


def rand_cx(n, seed=None):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))


# ══════════════════════════════════════════════════════════════════════════════
# Helper: reproduce the WRONG undo (current code) in pure NumPy
# ══════════════════════════════════════════════════════════════════════════════

def _wrong_undo(Q_bal, AA_bal, Z_bal, lscale, rscale):
    """Current (wrong) undo: applies rscale to columns of AA."""
    n = Q_bal.shape[0]
    lscale_inv = 1.0 / lscale
    rscale_inv = 1.0 / rscale

    C = Q_bal * lscale_inv[:, np.newaxis]          # diag(1/lscale) @ Q_bal
    Q_ret, R_L = np.linalg.qr(C)
    AA_ret = R_L @ AA_bal * rscale_inv[np.newaxis, :]  # columns of AA scaled
    Z_ret = Z_bal                                       # Z unchanged
    return Q_ret, AA_ret, Z_ret


def _correct_undo(Q_bal, AA_bal, Z_bal, lscale, rscale):
    """
    Correct two-sided undo:
      Left:  QR of  C_L = diag(1/lscale) @ Q_bal
      Right: RQ of  Y   = Z_bal^H @ diag(1/rscale)
      AA_ret = R_L @ AA_bal @ R_Y   (upper triangular)
      Z_ret  = Q_Y^H                (unitary)
    """
    lscale_inv = 1.0 / lscale
    rscale_inv = 1.0 / rscale

    # Left side: QR
    C = Q_bal * lscale_inv[:, np.newaxis]
    Q_ret, R_L = np.linalg.qr(C)

    # Right side: RQ of Y = Z_bal^H @ diag(1/rscale)
    Zh = Z_bal.conj().T
    Y = Zh * rscale_inv[np.newaxis, :]             # columns of Z^H scaled

    # RQ decomposition: Y = R_Y @ Q_Y  (R_Y upper triangular)
    # Via: Y^H = Q_Y^H @ R_Y^H, so QR of Y^H gives R_Y^H (lower tri -> flip)
    Q_Y_h, R_Y_h = np.linalg.qr(Y.conj().T)       # Y^H = Q_Y_h @ R_Y_h
    # Y = R_Y_h^H @ Q_Y_h^H, so R_Y = R_Y_h^H (lower tri) ...
    # Use the flip trick instead (same as _rq in production code):
    n = Y.shape[0]
    Yf = np.flipud(np.fliplr(Y.conj().T))
    Qf, Rf = np.linalg.qr(Yf)
    R_Y = np.flipud(np.fliplr(Rf.conj().T))
    Q_Y = np.flipud(np.fliplr(Qf.conj().T))
    # Y = R_Y @ Q_Y  (R_Y upper triangular, Q_Y unitary)

    Z_ret = Q_Y.conj().T                          # Q_Y^H
    AA_ret = R_L @ AA_bal @ R_Y
    return Q_ret, AA_ret, Z_ret


# ══════════════════════════════════════════════════════════════════════════════
# 1. Algebraic proof that column-scaling AA is wrong
# ══════════════════════════════════════════════════════════════════════════════

class TestUndoBalanceAlgebra:
    """
    Pure NumPy: verify the undo-balance algebra without touching _qz_core.
    These tests prove the bug exists independently of any TF code.
    """

    @pytest.mark.parametrize("n,seed", [(2, 1), (3, 2), (5, 3)])
    def test_wrong_undo_gives_wrong_reconstruction(self, n, seed):
        """
        With the current (wrong) undo, Q_ret @ AA_ret @ Z_ret^H ≠ A_orig.
        Error must be > 1e-6 for a generic (non-diagonal) matrix.
        """
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        B = np.zeros((n, n), dtype=np.complex128)

        # Fake a balanced QZ result using random unitary Q/Z and random AA
        Q_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        Z_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        AA_bal = np.triu(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))

        # Fake two-sided scaling with non-trivial rscale ≠ 1/lscale
        lscale = 2.0 ** rng.integers(-3, 4, size=n).astype(float)
        rscale = 2.0 ** rng.integers(-3, 4, size=n).astype(float)

        # "True" A_orig (for this fake scenario)
        A_bal_fake = Q_bal @ AA_bal @ Z_bal.conj().T
        A_orig = np.diag(1.0/lscale) @ A_bal_fake @ np.diag(1.0/rscale)

        Q_w, AA_w, Z_w = _wrong_undo(Q_bal, AA_bal, Z_bal, lscale, rscale)
        recon_wrong = Q_w @ AA_w @ Z_w.conj().T

        err_wrong = np.linalg.norm(recon_wrong - A_orig) / np.linalg.norm(A_orig)
        assert err_wrong > 1e-6, (
            f"Expected WRONG undo to give large error, got {err_wrong:.3e}. "
            f"If this is small, rscale happened to be all-1 (check seed).")

    @pytest.mark.parametrize("n,seed", [(2, 1), (3, 2), (5, 3)])
    def test_correct_undo_gives_exact_reconstruction(self, n, seed):
        """
        With the correct (RQ-based) undo, Q_ret @ AA_ret @ Z_ret^H = A_orig exactly.
        """
        rng = np.random.default_rng(seed)
        Q_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        Z_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        AA_bal = np.triu(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))

        lscale = 2.0 ** rng.integers(-3, 4, size=n).astype(float)
        rscale = 2.0 ** rng.integers(-3, 4, size=n).astype(float)

        A_bal_fake = Q_bal @ AA_bal @ Z_bal.conj().T
        A_orig = np.diag(1.0/lscale) @ A_bal_fake @ np.diag(1.0/rscale)

        Q_c, AA_c, Z_c = _correct_undo(Q_bal, AA_bal, Z_bal, lscale, rscale)
        recon_correct = Q_c @ AA_c @ Z_c.conj().T

        err = np.linalg.norm(recon_correct - A_orig) / max(np.linalg.norm(A_orig), 1e-300)
        assert err < 1e-12, (
            f"Correct undo must reconstruct exactly, got relative error {err:.3e}.")

    @pytest.mark.parametrize("n,seed", [(2, 1), (3, 2), (5, 3)])
    def test_correct_undo_Q_is_unitary(self, n, seed):
        """Q_ret from the correct undo must be unitary."""
        rng = np.random.default_rng(seed)
        Q_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        Z_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        AA_bal = np.triu(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        lscale = 2.0 ** rng.integers(-3, 4, size=n).astype(float)
        rscale = 2.0 ** rng.integers(-3, 4, size=n).astype(float)

        Q_c, _, _ = _correct_undo(Q_bal, AA_bal, Z_bal, lscale, rscale)
        np.testing.assert_allclose(
            Q_c @ Q_c.conj().T, np.eye(n), atol=1e-12,
            err_msg=f"Q_ret from correct undo must satisfy Q Q^H = I for n={n}")

    @pytest.mark.parametrize("n,seed", [(2, 1), (3, 2), (5, 3)])
    def test_correct_undo_Z_is_unitary(self, n, seed):
        """Z_ret from the correct undo must be unitary."""
        rng = np.random.default_rng(seed)
        Q_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        Z_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        AA_bal = np.triu(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        lscale = 2.0 ** rng.integers(-3, 4, size=n).astype(float)
        rscale = 2.0 ** rng.integers(-3, 4, size=n).astype(float)

        _, _, Z_c = _correct_undo(Q_bal, AA_bal, Z_bal, lscale, rscale)
        np.testing.assert_allclose(
            Z_c @ Z_c.conj().T, np.eye(n), atol=1e-12,
            err_msg=f"Z_ret from correct undo must satisfy Z Z^H = I for n={n}")

    @pytest.mark.parametrize("n,seed", [(2, 1), (3, 2), (5, 3)])
    def test_correct_undo_AA_is_upper_triangular(self, n, seed):
        """AA_ret = R_L @ AA_bal @ R_Y must be upper triangular."""
        rng = np.random.default_rng(seed)
        Q_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        Z_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        AA_bal = np.triu(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        lscale = 2.0 ** rng.integers(-3, 4, size=n).astype(float)
        rscale = 2.0 ** rng.integers(-3, 4, size=n).astype(float)

        _, AA_c, _ = _correct_undo(Q_bal, AA_bal, Z_bal, lscale, rscale)
        np.testing.assert_allclose(
            np.tril(AA_c, k=-1), np.zeros((n, n)), atol=1e-12,
            err_msg=f"AA_ret from correct undo must be upper triangular for n={n}")

    def test_rscale_identity_both_undos_agree(self):
        """
        When rscale = [1, 1, ..., 1], both the wrong and correct undos must give
        the same reconstruction (since diag(1) commutes with everything).
        This isolates the bug to the rscale path.
        """
        n = 4
        rng = np.random.default_rng(42)
        Q_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        Z_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        AA_bal = np.triu(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))

        lscale = 2.0 ** np.array([-2., 1., 3., -1.])
        rscale = np.ones(n)                         # rscale = 1 → no right correction

        A_bal_fake = Q_bal @ AA_bal @ Z_bal.conj().T
        A_orig = np.diag(1.0/lscale) @ A_bal_fake @ np.diag(1.0/rscale)

        Q_w, AA_w, Z_w = _wrong_undo(Q_bal, AA_bal, Z_bal, lscale, rscale)
        Q_c, AA_c, Z_c = _correct_undo(Q_bal, AA_bal, Z_bal, lscale, rscale)

        err_wrong   = np.linalg.norm(Q_w @ AA_w @ Z_w.conj().T - A_orig)
        err_correct = np.linalg.norm(Q_c @ AA_c @ Z_c.conj().T - A_orig)

        assert err_wrong   < 1e-11, f"Both should agree when rscale=1; wrong gave {err_wrong:.3e}"
        assert err_correct < 1e-11, f"Both should agree when rscale=1; correct gave {err_correct:.3e}"

    def test_lscale_identity_both_undos_agree(self):
        """
        When lscale = [1,...,1], both undos reduce to Q_ret = Q_bal (R_L = I).
        The bug is then purely in how rscale is applied.
        With lscale=1 and rscale≠1, the wrong undo scales columns of AA
        instead of correcting Z, giving Q @ (AA @ DR^{-1}) @ Z^H ≠ A.
        """
        n = 4
        rng = np.random.default_rng(99)
        Q_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        Z_bal = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
        AA_bal = np.triu(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))

        lscale = np.ones(n)                         # lscale = 1 → no left correction needed
        rscale = 2.0 ** np.array([-2., 1., 3., -1.])

        A_bal_fake = Q_bal @ AA_bal @ Z_bal.conj().T
        A_orig = np.diag(1.0/lscale) @ A_bal_fake @ np.diag(1.0/rscale)

        Q_w, AA_w, Z_w = _wrong_undo(Q_bal, AA_bal, Z_bal, lscale, rscale)
        Q_c, AA_c, Z_c = _correct_undo(Q_bal, AA_bal, Z_bal, lscale, rscale)

        err_wrong   = np.linalg.norm(Q_w @ AA_w @ Z_w.conj().T - A_orig)
        err_correct = np.linalg.norm(Q_c @ AA_c @ Z_c.conj().T - A_orig)

        assert err_wrong > 1e-6, (
            f"Wrong undo should fail when lscale=1 but rscale≠1; got {err_wrong:.3e}. "
            f"This confirms the bug is in the rscale path.")
        assert err_correct < 1e-11, (
            f"Correct undo must work even when lscale=1, rscale≠1; got {err_correct:.3e}.")


# ══════════════════════════════════════════════════════════════════════════════
# 2. Integration tests: end-to-end qz_decomposition with the corrected code
#    These will FAIL with the current code and PASS after the fix.
# ══════════════════════════════════════════════════════════════════════════════

class TestEndToEndAfterFix:
    """
    End-to-end tests using qz_decomposition.  These directly mirror the failing
    test_qz_industrial.py tests and will pass once _qz_core undo is corrected.
    """

    @pytest.mark.parametrize("n", [2, 3, 5, 8])
    def test_reconstruction_A(self, n):
        """Q @ AA @ Z^H must equal A to machine precision."""
        A = rand_cx(n, seed=n * 100 + 1)
        B = rand_cx(n, seed=n * 100 + 2)
        res = qz_decomposition(A, B)
        Q, Z, AA = np.asarray(res.Q), np.asarray(res.Z), np.asarray(res.AA)
        recon = Q @ AA @ Z.conj().T
        err = np.max(np.abs(recon - A))
        assert err < 1e-9, (
            f"A reconstruction error {err:.3e} > 1e-9 for n={n}. "
            f"Implies undo-balance is applying rscale to wrong side.")

    @pytest.mark.parametrize("n", [2, 3, 5, 8])
    def test_reconstruction_B(self, n):
        """Q @ BB @ Z^H must equal B to machine precision."""
        A = rand_cx(n, seed=n * 100 + 3)
        B = rand_cx(n, seed=n * 100 + 4)
        res = qz_decomposition(A, B)
        Q, Z, BB = np.asarray(res.Q), np.asarray(res.Z), np.asarray(res.BB)
        recon = Q @ BB @ Z.conj().T
        err = np.max(np.abs(recon - B))
        assert err < 1e-9, (
            f"B reconstruction error {err:.3e} > 1e-9 for n={n}.")

    @pytest.mark.parametrize("n", [2, 3, 5, 8])
    def test_Q_unitary(self, n):
        """Q @ Q^H = I."""
        A = rand_cx(n, seed=n * 200 + 1)
        B = rand_cx(n, seed=n * 200 + 2)
        Q = np.asarray(qz_decomposition(A, B, balance=False).Q)
        np.testing.assert_allclose(Q @ Q.conj().T, np.eye(n), atol=1e-10,
                                   err_msg=f"Q not unitary for n={n}")

    @pytest.mark.parametrize("n", [2, 3, 5, 8])
    def test_Z_unitary(self, n):
        """Z @ Z^H = I."""
        A = rand_cx(n, seed=n * 200 + 3)
        B = rand_cx(n, seed=n * 200 + 4)
        Z = np.asarray(qz_decomposition(A, B, balance=False).Z)
        np.testing.assert_allclose(Z @ Z.conj().T, np.eye(n), atol=1e-10,
                                   err_msg=f"Z not unitary for n={n}")

    @pytest.mark.parametrize("n", [3, 5, 8])
    def test_AA_upper_triangular(self, n):
        """AA must be upper triangular."""
        A = rand_cx(n, seed=n * 300 + 1)
        B = rand_cx(n, seed=n * 300 + 2)
        AA = np.asarray(qz_decomposition(A, B).AA)
        np.testing.assert_allclose(np.tril(AA, k=-1), np.zeros((n, n)), atol=1e-10,
                                   err_msg=f"AA not upper triangular for n={n}")

    def test_rscale_nontrivial_is_the_distinguishing_case(self):
        """
        Construct a matrix where rscale ≠ [1,...,1] to directly exercise the bug.
        Use the identity pair: _ggbal gives lscale=rscale=[1,...,1], so try a
        diagonal-scaled input where rscale will be non-trivial.
        """
        n = 4
        rng = np.random.default_rng(7)
        D = np.diag([1e-3, 1.0, 1e3, 1e6])
        A = D @ (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) @ D
        B = D @ (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) @ D

        # Check that _ggbal actually produces non-trivial rscale for this input
        A_bal, B_bal, lscale, rscale = _ggbal(
            tf.constant(A, CDTYPE), tf.constant(B, CDTYPE))
        lscale_np = np.asarray(lscale)
        rscale_np = np.asarray(rscale)

        assert not np.allclose(rscale_np, 1.0), (
            f"Expected non-trivial rscale for D-scaled input, got rscale={rscale_np}. "
            f"Test not exercising the bug.")

        # Now check end-to-end reconstruction
        res = qz_decomposition(A, B)
        Q, Z, AA = np.asarray(res.Q), np.asarray(res.Z), np.asarray(res.AA)
        recon = Q @ AA @ Z.conj().T
        err = np.max(np.abs(recon - A)) / max(np.max(np.abs(A)), 1.0)
        assert err < 1e-8, (
            f"Reconstruction relative error {err:.3e} for D-scaled input (n={n}). "
            f"rscale={rscale_np}, lscale={lscale_np}. "
            f"Fix: use RQ decomposition of Z^H @ diag(rscale_inv) in undo-balance.")