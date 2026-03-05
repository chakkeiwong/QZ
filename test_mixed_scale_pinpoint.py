"""
test_mixed_scale_pinpoint.py
============================
Pinpoint the root cause of the remaining failure:
    TestScaling::test_mixed_scale_rows_cols

The failing test uses D = diag([1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9]) and asserts
    Q @ S @ Z^H ≈ A_s = D @ A @ D  with rtol=1e-8.

Root-cause chain:
  (a) _ggbal on A_s = D @ rand @ D produces lscale_inv and rscale_inv whose
      maximum value grows with D_max (proportional to D_max for large ranges).
  (b) FIX-12 undo computes AA_ret = R_L @ AA_bal @ R_Y  where
          ||R_L||₂ ≈ max(lscale_inv)
          ||R_Y||₂ ≈ max(rscale_inv).
      QZ rounding errors O(ε) in AA_bal are amplified by ||R_L||·||R_Y||.
  (c) The amplified absolute error in AA_ret dominates the reconstruction of
      small-magnitude elements of A_s, giving large RELATIVE errors there.
  (d) QZ on A_bal itself is accurate — the error is entirely in the undo step.
"""

import numpy as np
import pytest
import tensorflow as tf

from qz_industrial import _ggbal, qz_decomposition, CDTYPE

# ── helper: reproduce FIX-12 undo in pure NumPy ──────────────────────────────

def _numpy_rq(M):
    """RQ decomposition M = R @ Q (R upper-triangular, Q unitary) via flip trick."""
    n = M.shape[0]
    Mf = np.flipud(np.fliplr(M.conj().T))
    Qf, Rf = np.linalg.qr(Mf)
    R = np.flipud(np.fliplr(Rf.conj().T))
    Q = np.flipud(np.fliplr(Qf.conj().T))
    return R, Q   # M = R @ Q


def _fix12_undo(Q_bal, AA_bal, BB_bal, Z_bal, lscale, rscale):
    """
    Apply the FIX-12 (QR/RQ) undo-balance in pure NumPy.

    Returns Q_ret, Z_ret, AA_ret, BB_ret, R_L, R_Y.
    R_L and R_Y are exposed so tests can measure amplification directly.
    """
    li = 1.0 / lscale          # lscale_inv  [n]
    ri = 1.0 / rscale          # rscale_inv  [n]

    # Left: QR of  C_L = diag(lscale_inv) @ Q_bal
    C_L = np.diag(li) @ Q_bal
    Q_ret, R_L = np.linalg.qr(C_L)

    # Right: RQ of  Y = Z_bal^H @ diag(rscale_inv)
    Y = Z_bal.conj().T * ri[np.newaxis, :]      # column-scale Z^H
    R_Y, Q_Y = _numpy_rq(Y)                     # Y = R_Y @ Q_Y
    Z_ret = Q_Y.conj().T                         # unitary

    AA_ret = R_L @ AA_bal @ R_Y
    BB_ret = R_L @ BB_bal @ R_Y
    return Q_ret, Z_ret, AA_ret, BB_ret, R_L, R_Y


# ── matrix-pair fixture ──────────────────────────────────────────────────────

D_FAIL = np.diag([1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9])   # exact D from failing test


def _make_D_scaled(D, seed=42):
    rng = np.random.default_rng(seed)
    n = D.shape[0]
    A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    B = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return D @ A @ D, D @ B @ D


# ═════════════════════════════════════════════════════════════════════════════
# 1.  Confirm _ggbal produces large lscale_inv / rscale_inv for D-scaled inputs
# ═════════════════════════════════════════════════════════════════════════════

class TestGgbalScaleRange:

    def test_lscale_inv_large_for_D_scaled_matrix(self):
        """
        For A_s = D @ rand @ D with D_max = 1e9, _ggbal must produce
        max(1/lscale) >> 1.  This is the amplification factor in FIX-12 undo.
        """
        A_s, B_s = _make_D_scaled(D_FAIL)
        _, _, lscale, rscale = _ggbal(tf.constant(A_s, CDTYPE),
                                      tf.constant(B_s, CDTYPE))
        ls_inv = 1.0 / np.asarray(lscale)
        rs_inv = 1.0 / np.asarray(rscale)

        max_ls = float(np.max(ls_inv))
        max_rs = float(np.max(rs_inv))

        print(f"\nlscale_inv = {ls_inv}")
        print(f"rscale_inv = {rs_inv}")
        print(f"max(lscale_inv) = {max_ls:.3e}  max(rscale_inv) = {max_rs:.3e}")
        print(f"Amplification bound = max(ls_inv)*max(rs_inv) = {max_ls*max_rs:.3e}")

        assert max_ls > 1e3, (
            f"max(lscale_inv) = {max_ls:.3e}. Expected > 1e3 for D_max=1e9. "
            f"This is the R_L spectral-norm; if it is large, FIX-12 amplifies errors.")
        assert max_rs > 1e3, (
            f"max(rscale_inv) = {max_rs:.3e}. Expected > 1e3.")
        assert max_ls * max_rs > 1e6, (
            f"Amplification bound {max_ls*max_rs:.3e} < 1e6. "
            f"Expected >> 1: QZ rounding (eps ≈ 1e-16) times this bound gives "
            f"absolute error that exceeds rtol=1e-8 for small elements.")

    @pytest.mark.parametrize("d_max", [1e2, 1e4, 1e6, 1e9])
    def test_amplification_grows_with_D_max(self, d_max):
        """
        max(lscale_inv) should grow as D_max increases, confirming that
        larger D_max leads to larger error amplification in FIX-12.
        """
        n = 6
        rng = np.random.default_rng(7)
        D = np.diag(np.geomspace(1.0, d_max, n))
        A_s, B_s = _make_D_scaled(D, seed=7)

        _, _, lscale, _ = _ggbal(tf.constant(A_s, CDTYPE),
                                  tf.constant(B_s, CDTYPE))
        max_ls_inv = float(np.max(1.0 / np.asarray(lscale)))
        print(f"D_max={d_max:.0e}: max(lscale_inv) = {max_ls_inv:.3e}")

        # For D_max >= 1e9 the amplification must be large enough to cause failure
        if d_max >= 1e9:
            assert max_ls_inv > 1e4, (
                f"max(lscale_inv) = {max_ls_inv:.3e} for D_max={d_max:.0e}. "
                f"Expected > 1e4. FIX-12 requires this to be small for accuracy.")

    def test_lscale_rscale_not_similarity_for_D_scaled(self):
        """
        For A_s = D @ rand @ D, the two-sided balancer uses lscale[i] ≠ 1/rscale[i]
        (non-similarity), so lscale[i] * rscale[i] ≠ 1 in general.

        This is WHY the two-sided approach was introduced (similarity balancing gives
        gamma ≈ 1 since row_norm[i] ≈ col_norm[i] for D @ rand @ D), but it also
        means the undo via QR/RQ involves potentially large R_L and R_Y.
        """
        A_s, B_s = _make_D_scaled(D_FAIL)
        _, _, lscale, rscale = _ggbal(tf.constant(A_s, CDTYPE),
                                      tf.constant(B_s, CDTYPE))
        ls = np.asarray(lscale)
        rs = np.asarray(rscale)
        product = ls * rs   # should be ≈ 1 for similarity; can differ for two-sided

        print(f"\nlscale = {ls}")
        print(f"rscale = {rs}")
        print(f"lscale * rscale = {product}   (=1 iff similarity transform)")

        max_dev = float(np.max(np.abs(product - 1.0)))
        print(f"max |lscale * rscale - 1| = {max_dev:.3e}")

        # Confirm it IS a non-similarity transform for this input
        # (if it were similarity, max_dev would be 0 and R_L @ ... @ R_Y would cancel)
        assert max_dev > 0.01, (
            f"|lscale*rscale - 1| = {max_dev:.3e} looks like a similarity transform. "
            f"For D@rand@D we expect non-similarity (lscale[i]*rscale[i] != 1), "
            f"which is why the QR/RQ undo is needed but also why it amplifies errors.")


# ═════════════════════════════════════════════════════════════════════════════
# 2.  Confirm QZ on balanced matrix is accurate (error is NOT from QZ)
# ═════════════════════════════════════════════════════════════════════════════

class TestQZOnBalancedMatrix:

    def test_qz_backward_error_on_balanced_pair_is_tiny(self):
        """
        QZ (balance=False) applied to A_bal and B_bal gives tiny relative backward error.
        This rules out QZ convergence as the cause of the test failure.
        """
        A_s, B_s = _make_D_scaled(D_FAIL)
        A_bal_tf, B_bal_tf, _, _ = _ggbal(tf.constant(A_s, CDTYPE),
                                           tf.constant(B_s, CDTYPE))
        A_bal = np.asarray(A_bal_tf)
        B_bal = np.asarray(B_bal_tf)

        res = qz_decomposition(A_bal, B_bal, balance=False)
        be_A = float(np.asarray(res.backward_error_A))
        be_B = float(np.asarray(res.backward_error_B))

        print(f"\nQZ on A_bal: backward_error_A = {be_A:.3e}, backward_error_B = {be_B:.3e}")

        assert be_A < 1e-10, (
            f"QZ backward error on BALANCED A_bal = {be_A:.3e}. Expected < 1e-10. "
            f"If this FAILS, the issue is in QZ convergence on the balanced matrix. "
            f"If it PASSES, the error comes entirely from the undo step.")
        assert be_B < 1e-10, (
            f"QZ backward error on BALANCED B_bal = {be_B:.3e}. Expected < 1e-10.")

    def test_balanced_matrix_all_row_col_norms_order_one(self):
        """
        After _ggbal, all off-diagonal row/col norms of |A_bal|+|B_bal| should
        be O(1), confirming the balancing succeeded and QZ should work well.
        """
        A_s, B_s = _make_D_scaled(D_FAIL)
        A_bal_tf, B_bal_tf, _, _ = _ggbal(tf.constant(A_s, CDTYPE),
                                           tf.constant(B_s, CDTYPE))
        AB = np.abs(np.asarray(A_bal_tf)) + np.abs(np.asarray(B_bal_tf))
        n = AB.shape[0]
        off = 1.0 - np.eye(n)

        row_norms = (AB * off).sum(axis=1)
        col_norms = (AB * off).sum(axis=0)
        max_rn = float(np.max(row_norms))
        max_cn = float(np.max(col_norms))
        print(f"\nMax off-diag row norm after _ggbal: {max_rn:.3e}")
        print(f"Max off-diag col norm after _ggbal: {max_cn:.3e}")

        assert max_rn < 500.0, (
            f"Max row norm {max_rn:.3e} >> 1 after balancing. "
            f"Balancing may not be converging; try increasing niter.")
        assert max_cn < 500.0, (
            f"Max col norm {max_cn:.3e} >> 1 after balancing.")


# ═════════════════════════════════════════════════════════════════════════════
# 3.  Show that the FIX-12 undo step amplifies the QZ rounding errors
# ═════════════════════════════════════════════════════════════════════════════

class TestUndoAmplification:

    def test_undo_amplifies_error_far_beyond_qz_accuracy(self):
        """
        CORE DIAGNOSTIC:
          - Relative backward error of QZ on A_bal  (before undo) ≈ 1e-12..1e-14
          - Relative backward error on A_s          (after  undo) >> 1e-8

        Since the undo is algebraically exact, any increase in error must come from
        amplification of QZ rounding errors via R_L @ AA_bal @ R_Y.
        """
        A_s, B_s = _make_D_scaled(D_FAIL)
        A_bal_tf, B_bal_tf, lscale, rscale = _ggbal(
            tf.constant(A_s, CDTYPE), tf.constant(B_s, CDTYPE))
        A_bal = np.asarray(A_bal_tf)
        B_bal = np.asarray(B_bal_tf)

        # QZ on balanced pair (no undo)
        res = qz_decomposition(A_bal, B_bal, balance=False)
        Q_b  = np.asarray(res.Q)
        Z_b  = np.asarray(res.Z)
        AA_b = np.asarray(res.AA)
        BB_b = np.asarray(res.BB)
        be_bal = float(np.asarray(res.backward_error_A))

        # Apply undo manually
        ls = np.asarray(lscale)
        rs = np.asarray(rscale)
        Q_r, Z_r, AA_r, BB_r, R_L, R_Y = _fix12_undo(Q_b, AA_b, BB_b, Z_b, ls, rs)

        be_orig = (np.linalg.norm(Q_r @ AA_r @ Z_r.conj().T - A_s, 'fro')
                   / np.linalg.norm(A_s, 'fro'))

        norm_RL = float(np.linalg.norm(R_L, 2))
        norm_RY = float(np.linalg.norm(R_Y, 2))
        amplification = be_orig / (be_bal + 1e-20)

        print(f"\nBackward error — balanced pair  : {be_bal:.3e}")
        print(f"Backward error — original pair  : {be_orig:.3e}")
        print(f"||R_L||₂                        : {norm_RL:.3e}")
        print(f"||R_Y||₂                        : {norm_RY:.3e}")
        print(f"||R_L||₂ × ||R_Y||₂            : {norm_RL * norm_RY:.3e}")
        print(f"Actual error amplification      : {amplification:.3e}")

        # QZ on balanced matrix must be accurate
        assert be_bal < 1e-10, (
            f"QZ on A_bal has backward error {be_bal:.3e} > 1e-10. "
            f"This test expects the issue to be in the UNDO step, not QZ.")

        # Undo must introduce significant error
        assert be_orig > 1e-5, (
            f"Undo backward error {be_orig:.3e} < 1e-5. "
            f"Expected large error due to amplification. "
            f"||R_L||·||R_Y|| = {norm_RL*norm_RY:.1e}.")

        # Amplification must be large
        assert amplification > 1e4, (
            f"Error amplification = {amplification:.1e} < 1e4. "
            f"Expected large amplification matching ||R_L||·||R_Y|| = {norm_RL*norm_RY:.1e}.")

    def test_R_L_and_R_Y_spectral_norms_match_lscale_inv_max(self):
        """
        Since C_L = diag(lscale_inv) @ Q_bal with Q_bal unitary:
            singular values of C_L = lscale_inv  (up to permutation)
        Therefore ||R_L||₂ = ||C_L||₂ = max(lscale_inv).

        Similarly ||R_Y||₂ = max(rscale_inv).

        This test verifies these relationships numerically, confirming that
        the amplification factor equals max(lscale_inv) × max(rscale_inv).
        """
        A_s, B_s = _make_D_scaled(D_FAIL)
        A_bal_tf, B_bal_tf, lscale, rscale = _ggbal(
            tf.constant(A_s, CDTYPE), tf.constant(B_s, CDTYPE))
        A_bal = np.asarray(A_bal_tf)
        B_bal = np.asarray(B_bal_tf)

        res = qz_decomposition(A_bal, B_bal, balance=False)
        Q_b  = np.asarray(res.Q)
        Z_b  = np.asarray(res.Z)
        AA_b = np.asarray(res.AA)
        BB_b = np.asarray(res.BB)

        ls_inv = 1.0 / np.asarray(lscale)
        rs_inv = 1.0 / np.asarray(rscale)

        # Directly compute R_L and R_Y
        C_L = np.diag(ls_inv) @ Q_b
        _, R_L = np.linalg.qr(C_L)
        Y = Z_b.conj().T * rs_inv[np.newaxis, :]
        R_Y, _ = _numpy_rq(Y)

        norm_RL = float(np.linalg.norm(R_L, 2))
        norm_RY = float(np.linalg.norm(R_Y, 2))
        max_ls = float(np.max(ls_inv))
        max_rs = float(np.max(rs_inv))

        print(f"\n||R_L||₂ = {norm_RL:.3e},  max(lscale_inv) = {max_ls:.3e}")
        print(f"||R_Y||₂ = {norm_RY:.3e},  max(rscale_inv) = {max_rs:.3e}")

        # ||R_L||₂ should equal max(lscale_inv) within 50% (QR column pivoting may reorder)
        assert abs(norm_RL - max_ls) / max_ls < 0.5, (
            f"||R_L||₂ = {norm_RL:.3e} differs from max(lscale_inv) = {max_ls:.3e} "
            f"by more than 50%. This challenges the amplification model.")

        assert abs(norm_RY - max_rs) / max_rs < 0.5, (
            f"||R_Y||₂ = {norm_RY:.3e} differs from max(rscale_inv) = {max_rs:.3e} "
            f"by more than 50%.")

    def test_synthetic_perturbation_amplified_by_R_L_R_Y(self):
        """
        Add a controlled perturbation δ to AA_bal and measure how much it
        grows in AA_ret = R_L @ (AA_bal + δ) @ R_Y.

        Expected amplification: ||δ_ret||_F / ||δ||_F ≈ ||R_L||₂ × ||R_Y||₂.

        This directly verifies the error amplification mechanism without relying
        on QZ convergence details.
        """
        A_s, B_s = _make_D_scaled(D_FAIL)
        A_bal_tf, B_bal_tf, lscale, rscale = _ggbal(
            tf.constant(A_s, CDTYPE), tf.constant(B_s, CDTYPE))
        A_bal = np.asarray(A_bal_tf)
        B_bal = np.asarray(B_bal_tf)

        res = qz_decomposition(A_bal, B_bal, balance=False)
        Q_b  = np.asarray(res.Q)
        Z_b  = np.asarray(res.Z)
        AA_b = np.asarray(res.AA)
        BB_b = np.asarray(res.BB)

        ls = np.asarray(lscale)
        rs = np.asarray(rscale)
        ls_inv = 1.0 / ls
        rs_inv = 1.0 / rs

        # Build R_L and R_Y once
        C_L = np.diag(ls_inv) @ Q_b
        _, R_L = np.linalg.qr(C_L)
        Y = Z_b.conj().T * rs_inv[np.newaxis, :]
        R_Y, _ = _numpy_rq(Y)
        norm_RL = float(np.linalg.norm(R_L, 2))
        norm_RY = float(np.linalg.norm(R_Y, 2))

        # Synthetic perturbation to AA_bal: representative of QZ rounding error
        rng = np.random.default_rng(99)
        n = AA_b.shape[0]
        delta_in = 1e-14 * np.triu(
            rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))

        delta_out = R_L @ delta_in @ R_Y

        actual_ampl  = float(np.linalg.norm(delta_out, 'fro') /
                             np.linalg.norm(delta_in,  'fro'))
        predict_ampl = norm_RL * norm_RY

        print(f"\n||δ_in ||_F  = {np.linalg.norm(delta_in, 'fro'):.3e}")
        print(f"||δ_out||_F  = {np.linalg.norm(delta_out,'fro'):.3e}")
        print(f"Actual amplification   = {actual_ampl:.3e}")
        print(f"Predicted (||RL||·||RY||) = {predict_ampl:.3e}")

        # Actual amplification must be within 2 orders of magnitude of prediction
        assert actual_ampl > predict_ampl / 100, (
            f"Actual amplification {actual_ampl:.3e} << predicted {predict_ampl:.3e}. "
            f"Error model may be wrong.")
        assert actual_ampl < predict_ampl * 100, (
            f"Actual amplification {actual_ampl:.3e} >> predicted {predict_ampl:.3e}.")

        # The amplification must be large enough to explain the test failure
        # (QZ error ~1e-14 × amplification >> rtol=1e-8 for small elements)
        assert actual_ampl > 1e6, (
            f"Amplification = {actual_ampl:.3e} < 1e6. "
            f"QZ error ~1e-14 × {actual_ampl:.0e} = {1e-14*actual_ampl:.1e}. "
            f"For A_s[0,0] ~ 1e-12, relative error = {1e-14*actual_ampl/1e-12:.1e} >> 1e-8.")


# ═════════════════════════════════════════════════════════════════════════════
# 4.  Show the error profile: small elements hit hardest
# ═════════════════════════════════════════════════════════════════════════════

class TestErrorProfile:

    def test_small_elements_have_largest_relative_error(self):
        """
        The absolute error from undo amplification is roughly uniform across
        all elements of A_s.  But for small-magnitude elements (A_s[0,0] ~ 1e-12),
        the RELATIVE error can be enormous, while large elements (A_s[5,5] ~ 1e18)
        are unaffected.  This explains the specific failing elements in the test.
        """
        A_s, B_s = _make_D_scaled(D_FAIL)
        A_bal_tf, B_bal_tf, lscale, rscale = _ggbal(
            tf.constant(A_s, CDTYPE), tf.constant(B_s, CDTYPE))
        A_bal = np.asarray(A_bal_tf)
        B_bal = np.asarray(B_bal_tf)

        res = qz_decomposition(A_bal, B_bal, balance=False)
        Q_b  = np.asarray(res.Q)
        Z_b  = np.asarray(res.Z)
        AA_b = np.asarray(res.AA)
        BB_b = np.asarray(res.BB)

        Q_r, Z_r, AA_r, BB_r, R_L, R_Y = _fix12_undo(
            Q_b, AA_b, BB_b, Z_b, np.asarray(lscale), np.asarray(rscale))

        recon = Q_r @ AA_r @ Z_r.conj().T
        abs_err = np.abs(recon - A_s)
        abs_A   = np.abs(A_s)
        rel_err = abs_err / (abs_A + 1e-300)

        # Split elements by magnitude
        tiny_mask  = abs_A < 1e-3    # D[0]*D[j] products: A_s[0,:], A_s[1,0]
        large_mask = abs_A > 1e6     # D[5]*D[j] products: A_s[5,:], A_s[:,5]

        max_rel_tiny  = float(np.max(rel_err[tiny_mask]))  if tiny_mask.any()  else 0.0
        max_rel_large = float(np.max(rel_err[large_mask])) if large_mask.any() else 0.0

        print(f"\nMax relative error for |A_s| <  1e-3 (small):  {max_rel_tiny:.3e}")
        print(f"Max relative error for |A_s| >  1e+6 (large):  {max_rel_large:.3e}")
        print(f"\nElement-wise absolute and relative errors (row 0, D[0]=1e-6):")
        D_vals = np.diag(D_FAIL)
        for j in range(6):
            print(f"  j={j} D[j]={D_vals[j]:.0e}: "
                  f"|A_s|={abs_A[0,j]:.2e} "
                  f"abs_err={abs_err[0,j]:.2e} "
                  f"rel_err={rel_err[0,j]:.2e}")

        # Small elements must have much worse relative error than large elements
        assert max_rel_tiny > 1e-5, (
            f"Max relative error for tiny elements = {max_rel_tiny:.3e}. "
            f"Expected > 1e-5 (confirming FIX-12 undo amplifies error for small elements).")

        assert max_rel_tiny > max_rel_large * 100, (
            f"Small elements (max_rel={max_rel_tiny:.3e}) should have >> 100× "
            f"worse relative error than large elements (max_rel={max_rel_large:.3e}). "
            f"Got ratio = {max_rel_tiny/(max_rel_large+1e-300):.1f}×.")

    def test_absolute_error_roughly_uniform_across_all_elements(self):
        """
        The absolute reconstruction error should be roughly the same for all
        elements (bounded by ||R_L||·||AA_bal||·||R_Y||·ε), whereas the
        relative error varies wildly with element magnitude.

        Confirming uniform absolute error rules out element-specific bugs and
        points to a global amplification as the cause.
        """
        A_s, B_s = _make_D_scaled(D_FAIL)
        A_bal_tf, B_bal_tf, lscale, rscale = _ggbal(
            tf.constant(A_s, CDTYPE), tf.constant(B_s, CDTYPE))
        A_bal = np.asarray(A_bal_tf)
        B_bal = np.asarray(B_bal_tf)

        res = qz_decomposition(A_bal, B_bal, balance=False)
        Q_b  = np.asarray(res.Q)
        Z_b  = np.asarray(res.Z)
        AA_b = np.asarray(res.AA)
        BB_b = np.asarray(res.BB)

        Q_r, Z_r, AA_r, BB_r, R_L, R_Y = _fix12_undo(
            Q_b, AA_b, BB_b, Z_b, np.asarray(lscale), np.asarray(rscale))

        recon   = Q_r @ AA_r @ Z_r.conj().T
        abs_err = np.abs(recon - A_s)
        abs_A   = np.abs(A_s)

        max_abs_err = float(np.max(abs_err))
        min_abs_err = float(np.min(abs_err[abs_err > 0]))
        abs_err_range = max_abs_err / (min_abs_err + 1e-300)

        # Element magnitude spans 1e30: A_s[0,0] ~ 1e-12, A_s[5,5] ~ 1e18
        magnitude_range = float(np.max(abs_A) / (np.min(abs_A[abs_A > 0]) + 1e-300))

        print(f"\nElement magnitude range: {magnitude_range:.3e}")
        print(f"Absolute error range:    {abs_err_range:.3e}")
        print(f"(If abs_err_range << magnitude_range, errors are roughly uniform.)")

        # Absolute error range should be much smaller than element magnitude range
        assert abs_err_range < magnitude_range / 1e10, (
            f"Absolute error range {abs_err_range:.3e} is not << element magnitude "
            f"range {magnitude_range:.3e}. "
            f"Expected abs_err to be roughly uniform (set by amplification), "
            f"while magnitudes span {magnitude_range:.0e}×.")


# ═════════════════════════════════════════════════════════════════════════════
# 5.  Parametric tests: error grows with D_max, passes for small D_max
# ═════════════════════════════════════════════════════════════════════════════

class TestErrorVsDmax:

    @pytest.mark.parametrize("d_max,should_pass_rtol8", [
        (1e2,  True),
        (1e4,  None),   # borderline — just measure
        (1e6,  False),
        (1e9,  False),
    ])
    def test_reconstruction_error_grows_with_D_max(self, d_max, should_pass_rtol8):
        """
        Parametric test: as D_max increases, reconstruction accuracy degrades.
        For small D_max (1e2) the rtol=1e-8 test should pass.
        For large D_max (1e6, 1e9) it should fail.

        This confirms D_max (and the resulting lscale_inv magnitude) as the
        root cause, not a specific matrix structure or code path.
        """
        n = 6
        rng = np.random.default_rng(42)
        D = np.diag(np.geomspace(1.0 / d_max, d_max, n))
        A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        B = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        A_s = D @ A @ D
        B_s = D @ B @ D

        A_bal_tf, B_bal_tf, lscale, rscale = _ggbal(
            tf.constant(A_s, CDTYPE), tf.constant(B_s, CDTYPE))
        A_bal = np.asarray(A_bal_tf)
        B_bal = np.asarray(B_bal_tf)

        res = qz_decomposition(A_bal, B_bal, balance=False)
        Q_b  = np.asarray(res.Q)
        Z_b  = np.asarray(res.Z)
        AA_b = np.asarray(res.AA)
        BB_b = np.asarray(res.BB)

        Q_r, Z_r, AA_r, BB_r, R_L, R_Y = _fix12_undo(
            Q_b, AA_b, BB_b, Z_b, np.asarray(lscale), np.asarray(rscale))

        recon   = Q_r @ AA_r @ Z_r.conj().T
        abs_err = np.abs(recon - A_s)
        rel_err = abs_err / (np.abs(A_s) + 1e-300)
        max_rel = float(np.max(rel_err))

        norm_RL = float(np.linalg.norm(R_L, 2))
        norm_RY = float(np.linalg.norm(R_Y, 2))

        print(f"\nd_max={d_max:.0e}: "
              f"max_rel_err={max_rel:.3e}  "
              f"||R_L||={norm_RL:.2e}  ||R_Y||={norm_RY:.2e}")

        if should_pass_rtol8 is True:
            assert max_rel < 1e-8, (
                f"d_max={d_max:.0e}: max relative error {max_rel:.3e} > 1e-8. "
                f"Expected this small D_max to satisfy rtol=1e-8.")
        elif should_pass_rtol8 is False:
            assert max_rel > 1e-8, (
                f"d_max={d_max:.0e}: max relative error {max_rel:.3e} < 1e-8. "
                f"Expected FIX-12 undo to FAIL rtol=1e-8 for this D_max. "
                f"If this assertion fails, FIX-12 is more stable than expected "
                f"(which would be good news, but requires explanation).")

    def test_qz_on_balanced_always_accurate_regardless_of_D_max(self):
        """
        Regardless of D_max, QZ on the BALANCED matrix should be accurate.
        This confirms the issue is purely in the undo step, not in QZ convergence.
        """
        for d_max in [1e2, 1e6, 1e9]:
            n = 6
            rng = np.random.default_rng(42)
            D = np.diag(np.geomspace(1.0 / d_max, d_max, n))
            A_s = D @ (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) @ D
            B_s = D @ (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) @ D

            A_bal = np.asarray(_ggbal(tf.constant(A_s, CDTYPE),
                                      tf.constant(B_s, CDTYPE))[0])
            B_bal = np.asarray(_ggbal(tf.constant(A_s, CDTYPE),
                                      tf.constant(B_s, CDTYPE))[1])

            res = qz_decomposition(A_bal, B_bal, balance=False)
            be = float(np.asarray(res.backward_error_A))

            print(f"d_max={d_max:.0e}: QZ backward error on A_bal = {be:.3e}")

            assert be < 1e-10, (
                f"d_max={d_max:.0e}: QZ backward error on BALANCED matrix = {be:.3e}. "
                f"Expected < 1e-10 regardless of D_max. "
                f"If this fails, balancing is insufficient and QZ itself struggles.")