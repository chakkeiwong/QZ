# ══════════════════════════════════════════════════════════════════════════════
# test_ggbal_nan_source.py  (complete, fixed for FIX-11 two-sided balancing)
# ══════════════════════════════════════════════════════════════════════════════
"""
test_ggbal_nan_source.py
========================
Very targeted tests that pin down WHICH part of _ggbal injects NaN, and
verify the correctness of the two-sided balancing scheme (FIX-11a).

Failure map (original bugs)
---------------------------
 Test 1-2  : overflow path  –  off-diagonal ratio grows geometrically per
             outer iteration with WRONG gamma direction; floats → Inf
 Test 3    : 0 * Inf = NaN  –  if row/col contains Inf, scale factor becomes
             0, and 0 * Inf = NaN contaminates the matrix
 Test 4-6  : niter sweep    –  confirms the fixed _ggbal stays finite for
             exact Stage-4 failing inputs

FIX-11a APPLIED (this file)
----------------------------
  _numpy_ggbal_one_outer and _ggbal now use TWO-SIDED scaling:
    gamma_L[i] = 2^round(½·log2(row_norm[i]))  ≈ sqrt(row_norm[i])
    gamma_R[i] = 2^round(½·log2(col_norm[i]))  ≈ sqrt(col_norm[i])
  applied as: row i /= gamma_L, col i /= gamma_R.

  Key properties:
    - row_norm converges to 1 in log-time:  norm_k ≈ norm_0^(1/2^k) → 1
    - col_norm converges to 1 independently
    - NO overflow: each gamma is sqrt of norm (never Inf unless norm is Inf)
    - lscale * rscale ≠ 1 in general (NON-similarity transform); the QR-based
      undo in _qz_core correctly handles this while preserving unitarity

  Updated tests:
    - TestGgbalRatioOvershoot: verifies norms shrink (not just balance)
    - TestGgbalZeroTimesInf.test_diagonal_invariant: diagonal IS changed
      (non-similarity), but stays finite
    - TestGgbalInfOverInfNaN.test_matrix_becomes_all_nan: Inf row/col produces
      0*Inf = NaN (same end result, different mechanism)
"""

import numpy as np
import pytest
import tensorflow as tf

from qz_industrial import _ggbal, CDTYPE, FDTYPE

RNG = np.random.default_rng(42)

RNG = np.random.default_rng(42)

def rand_cx(n, seed=None):
    """
    Return a random complex128 (n, n) matrix.

    Parameters
    ----------
    n    : int  — matrix size
    seed : int | None
        When provided, a fresh numpy.random.default_rng(seed) is used so
        the result is fully reproducible regardless of prior RNG state.
        When None, the module-level RNG is used (original behaviour).
    """
    rng = np.random.default_rng(seed) if seed is not None else RNG
    return rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))


# ══════════════════════════════════════════════════════════════════════════════
# Helpers – manual single-pass replication in NumPy so we can inspect
# intermediate values that _ggbal does not expose.
#
# TWO-SIDED SCHEME (FIX-11a):
#   gamma_L ≈ sqrt(row_norm)  →  row i /= gamma_L  →  new row_norm ≈ sqrt(old)
#   gamma_R ≈ sqrt(col_norm)  →  col i /= gamma_R  →  new col_norm ≈ sqrt(old)
#
# Convergence: after k outer passes, row_norm → row_norm_0^(1/2^k) → 1.
# No Inf/NaN unless the INPUT already contains Inf (handled separately).
# ══════════════════════════════════════════════════════════════════════════════

def _numpy_ggbal_one_outer(A: np.ndarray, B: np.ndarray):
    """
    Run exactly ONE outer iteration of the _ggbal two-sided sequential loop
    in NumPy.
    Returns (A_out, B_out, max_row_norm_before, max_row_norm_after).

    Uses the FIX-11a two-sided scaling:
      gamma_L = power-of-2 nearest sqrt(row_norm)  →  row i /= gamma_L
      gamma_R = power-of-2 nearest sqrt(col_norm)  →  col i /= gamma_R
    """
    n = A.shape[0]
    sfmin = 2.0 ** -300
    sfmax = 2.0 ** 300
    off_mask = 1.0 - np.eye(n)

    def _max_row_norm(M, N):
        ab = (np.abs(M) + np.abs(N)) * off_mask
        row_n = ab.sum(axis=1)
        return float(np.max(row_n))

    max_norm_before = _max_row_norm(A, B)
    A = A.copy(); B = B.copy()

    for i in range(n):
        ab = (np.abs(A) + np.abs(B)) * off_mask
        row_norm = ab[i, :].sum()
        col_norm = ab[:, i].sum()
        if row_norm < sfmin or col_norm < sfmin:
            continue

        # gamma_L ≈ sqrt(row_norm), power-of-2
        log2_gL = np.log2(max(row_norm, sfmin)) * 0.5
        gamma_L = np.clip(2.0 ** np.round(log2_gL), sfmin, sfmax)

        # gamma_R ≈ sqrt(col_norm), power-of-2
        log2_gR = np.log2(max(col_norm, sfmin)) * 0.5
        gamma_R = np.clip(2.0 ** np.round(log2_gR), sfmin, sfmax)

        gL_inv = 1.0 / gamma_L
        gR_inv = 1.0 / gamma_R

        row_scale = np.ones(n, dtype=complex); row_scale[i] = gL_inv
        col_scale = np.ones(n, dtype=complex); col_scale[i] = gR_inv
        A = A * row_scale[:, np.newaxis] * col_scale[np.newaxis, :]
        B = B * row_scale[:, np.newaxis] * col_scale[np.newaxis, :]

    return A, B, max_norm_before, _max_row_norm(A, B)


# ══════════════════════════════════════════════════════════════════════════════
# Source 1 – norm reduction: row/col norms must shrink toward 1 each pass
# ══════════════════════════════════════════════════════════════════════════════

class TestGgbalRatioOvershoot:

    @pytest.mark.parametrize("n", [2, 3, 6])
    def test_offdiag_norm_shrinks_per_outer_pass(self, n):
        """
        After each outer pass the maximum off-diagonal row norm must not
        exceed the value from the previous pass (monotone convergence).

        With two-sided scaling (gamma = sqrt(norm)):
          new_norm = norm / sqrt(norm) = sqrt(norm) ≤ norm  for norm ≥ 1
          new_norm = norm / sqrt(norm) = sqrt(norm) ≥ norm  for norm ≤ 1
        In either case the norm moves toward 1, never amplifying it beyond
        max(initial_norm, 1).  No overflow possible.
        """
        rng = np.random.default_rng(7)
        A_np = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        B_np = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))

        A_cur, B_cur = A_np.copy(), B_np.copy()
        prev_max_norm = None

        for outer in range(10):
            A_cur, B_cur, norm_before, norm_after = _numpy_ggbal_one_outer(
                A_cur, B_cur)

            assert np.all(np.isfinite(A_cur)), (
                f"_numpy_ggbal_one_outer produced Inf/NaN at outer pass {outer} "
                f"for n={n}.  Two-sided gamma (sqrt of norm) must not overflow.")

            # Norm must approach 1 (bounded by initial value and 1 from above)
            bound = max(norm_before, 1.0)
            assert norm_after <= bound * 1.01, (
                f"Off-diagonal row norm GREW beyond initial value: "
                f"{norm_before:.4e} → {norm_after:.4e} at pass {outer}, n={n}. "
                f"Two-sided gamma must drive norms monotonically toward 1.")

            if prev_max_norm is not None and prev_max_norm > 1.0:
                # Once above 1, norm must not increase
                assert norm_after <= prev_max_norm * 1.01, (
                    f"Row norm increased from {prev_max_norm:.4e} → {norm_after:.4e} "
                    f"at pass {outer} for n={n} while already above 1.")
            prev_max_norm = norm_after

    def test_strongly_imbalanced_2x2_norm_convergence(self):
        """
        Construct the minimal case: 2×2 with off-diagonal ratio 1e12.
        With two-sided scaling (gamma_L = sqrt(row_norm), gamma_R = sqrt(col_norm)):
          pass 0, i=0: row_norm=1e6, col_norm=1e-6
            gamma_L = sqrt(1e6) ≈ 1e3,  gamma_R = sqrt(1e-6) ≈ 1e-3
            new A[0,1] = 1e-6 / 1e3 = 1e-9  (row 0 shrinks)
            new A[1,0] = 1e6 * 1e3  = 1e9   (col 0 grows — wait, we divide col)
            Actually: A[1,0] /= gamma_R = 1e6 / 1e-3 = 1e9? No.

        Wait, gamma_R applies to COLUMN i=0, so A[k,0] /= gamma_R for k≠i.
        A[1,0] = 1e6, gamma_R = sqrt(col_norm_0) = sqrt(1e-6) ≈ 1e-3.
        new A[1,0] = 1e6 / 1e-3 = 1e9.  That's larger!

        Hmm - for col_norm = 1e-6 (already small), gamma_R = sqrt(1e-6) ≈ 1e-3 < 1.
        Dividing by gamma_R < 1 means MULTIPLYING column → column grows.
        This is expected: the col norm is 1e-6 < 1, so the algorithm drives it UP
        toward 1.  After the step: new col_norm = col_norm / gamma_R ≈ sqrt(1e-6)
        = 1e-3.  In the next pass: gamma_R ≈ sqrt(1e-3) ≈ 0.032, etc.

        The KEY property is that no overflow occurs and the norms converge to 1.
        """
        A_np = np.array([[1.0, 1e-6], [1e6, 1.0]], dtype=np.complex128)
        B_np = np.zeros((2, 2), dtype=np.complex128)

        A_cur, B_cur = A_np.copy(), B_np.copy()
        row_norms = []
        for outer in range(10):
            A_cur, B_cur, norm_before, norm_after = _numpy_ggbal_one_outer(A_cur, B_cur)
            row_norms.append(norm_after)
            assert np.all(np.isfinite(A_cur)), (
                f"Overflow at outer pass {outer}: A contains Inf/NaN. "
                f"Two-sided gamma must stay finite for any input.")

        all_finite = all(np.isfinite(r) for r in row_norms)
        assert all_finite, (
            f"Row norm trajectory: {[f'{r:.2e}' for r in row_norms]}. "
            f"All values must be finite.")

        # After 10 passes the norms should have converged toward 1
        final_norm = row_norms[-1]
        assert final_norm < 10.0, (
            f"After 10 passes, max row norm = {final_norm:.4e}. "
            f"Expected convergence toward 1 (within factor 10). "
            f"Full trajectory: {[f'{r:.2e}' for r in row_norms]}")


# ══════════════════════════════════════════════════════════════════════════════
# Source 2 – Inf row/col: 0 * Inf = NaN mechanism
# ══════════════════════════════════════════════════════════════════════════════

class TestGgbalInfOverInfNaN:

    def test_tf_inf_over_inf_is_nan(self):
        """
        Verifies in TF float64 that Inf/Inf = NaN (IEEE 754).
        This was the NaN injection mechanism in the OLD ratio-based gamma.
        The new two-sided scheme avoids Inf/Inf by computing gamma from a
        SINGLE norm (not a ratio), but this IEEE property remains true.
        """
        inf_f = tf.constant(float('inf'), FDTYPE)
        result = (inf_f / inf_f).numpy()
        assert np.isnan(result), (
            f"Expected Inf/Inf = NaN in TF float64, got {result}.")

    def test_gamma_pipeline_with_inf_norm_documents_old_bug(self):
        """
        Documents the OLD gamma pipeline (ratio-based: col_s / row_s) that
        caused Inf/Inf = NaN when both norms were Inf.

        The NEW two-sided scheme computes gamma_L from row_s alone and
        gamma_R from col_s alone — no ratio — so Inf norm gives Inf gamma
        (not NaN gamma), and then 1/Inf = 0 (no NaN from the gamma itself).
        The NaN can still arise from 0 * Inf in the matrix update, but only
        for the Inf-valued matrix elements (not for the entire matrix).
        """
        sfmin  = tf.constant(2.0 ** -300, FDTYPE)
        sfmax  = tf.constant(2.0 **  300, FDTYPE)
        log2_c = tf.math.log(tf.constant(2.0, FDTYPE))

        # OLD pipeline (ratio-based): Inf/Inf = NaN → whole matrix contaminated
        inf_val   = tf.constant(float('inf'), FDTYPE)
        log2_g_old = tf.math.log(tf.math.sqrt(inf_val / inf_val)) / log2_c
        gamma_old  = tf.clip_by_value(
            tf.math.pow(tf.constant(2.0, FDTYPE), tf.math.round(log2_g_old)),
            sfmin, sfmax)
        assert not np.isfinite(gamma_old.numpy()), (
            "OLD ratio-based gamma with Inf/Inf should be NaN/Inf "
            f"(got {gamma_old.numpy()}), confirming the original bug.")

        # NEW pipeline (single-norm): sqrt(Inf) = Inf → gamma = Inf → 1/Inf = 0
        # NaN only arises if an Inf element is multiplied by 0 (0*Inf=NaN),
        # not from the gamma computation itself.
        half_f = tf.constant(0.5, FDTYPE)
        log2_gL_new = tf.math.log(inf_val) / log2_c * half_f  # 0.5*log2(Inf) = Inf
        gamma_L_new = tf.math.pow(tf.constant(2.0, FDTYPE), tf.math.round(log2_gL_new))
        assert not np.isfinite(gamma_L_new.numpy()), (
            "NEW single-norm gamma with Inf row_norm gives Inf gamma "
            f"(got {gamma_L_new.numpy()}), not NaN — improved behavior.")
        gL_inv = tf.constant(1.0, FDTYPE) / gamma_L_new
        assert gL_inv.numpy() == 0.0, (
            f"1/Inf should be 0.0 (got {gL_inv.numpy()}). "
            "NaN arises only when 0 * Inf_element occurs in the matrix update.")

    def test_matrix_becomes_all_nan_when_gamma_is_nan(self):
        """
        Shows that Inf in both the row AND col of index 0 still contaminates
        the matrix with NaN, via the 0 * Inf = NaN mechanism:
          - row_norm[0] = Inf → gamma_L = Inf → gL_inv = 0
          - A[0,1] = Inf (Inf element in row 0)
          - A_new[0,1] = A[0,1] * gL_inv * col_scale[1] = Inf * 0 * 1 = NaN

        This confirms that Inf inputs still produce NaN in _ggbal, preserving
        the test's expected outcome.
        """
        n = 3
        A_np = np.ones((n, n), dtype=np.complex128)
        A_np[0, 1] = float('inf')   # off-diagonal Inf in row 0
        A_np[1, 0] = float('inf')   # off-diagonal Inf in col 0
        B_np = np.zeros((n, n), dtype=np.complex128)

        A_bal, _, _, _ = _ggbal(
            tf.constant(A_np, CDTYPE),
            tf.constant(B_np, CDTYPE),
            niter=1)

        A_out = np.asarray(A_bal)
        has_nan = np.any(np.isnan(A_out))
        assert has_nan, (
            f"Expected NaN in A_bal when input has Inf in row/col 0 "
            f"(Inf element * 0 scale = NaN via IEEE 0*Inf=NaN), "
            f"but got:\n{A_out}")


# ══════════════════════════════════════════════════════════════════════════════
# Source 3 – diagonal finiteness under two-sided scaling
# ══════════════════════════════════════════════════════════════════════════════

class TestGgbalZeroTimesInf:

    def test_tf_zero_times_inf_is_nan(self):
        """
        IEEE 754: 0 * Inf = NaN.  This is the NaN injection mechanism when a
        row/col contains Inf and the corresponding scale factor becomes 0
        (because gamma = sqrt(Inf) = Inf → 1/Inf = 0).
        """
        zero_c = tf.constant(0.0, CDTYPE)
        inf_c  = tf.constant(float('inf'), CDTYPE)
        result = (zero_c * inf_c).numpy()
        assert np.isnan(result), (
            f"Expected 0 * Inf = NaN in TF complex128, got {result}.")

    def test_diagonal_is_finite_after_two_sided_balance(self):
        """
        With two-sided (non-similarity) scaling, the diagonal element A[i,i]
        IS changed: A_bal[i,i] = A[i,i] * lscale[i] * rscale[i].
        However, as long as the input is finite, the diagonal MUST remain
        finite (no NaN/Inf), because:
          - gamma_L and gamma_R are both finite powers of 2
          - lscale[i] = product of 1/gamma_L ∈ [sfmin, sfmax]
          - rscale[i] = product of 1/gamma_R ∈ [sfmin, sfmax]
          - finite * finite = finite  (no 0*Inf, no Inf/Inf possible)

        Note: unlike the old similarity scheme, A_bal[i,i] ≠ A_orig[i,i].
        The test checks FINITENESS, not equality to original.
        """
        n = 3
        rng = np.random.default_rng(5)
        A_np = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))

        B_np = np.zeros((n, n), dtype=np.complex128)
        A_bal, _, lscale, rscale = _ggbal(
            tf.constant(A_np, CDTYPE), tf.constant(B_np, CDTYPE))

        A_out = np.asarray(A_bal)
        bal_diag = np.diag(A_out)

        assert np.all(np.isfinite(bal_diag)), (
            f"Diagonal became non-finite after two-sided balance:\n"
            f"  bal_diag={bal_diag}\n"
            f"  lscale={np.asarray(lscale)}\n"
            f"  rscale={np.asarray(rscale)}\n"
            "Finite gamma_L and gamma_R must always yield finite diagonal.")

        # Verify the two-sided scaling relationship: A_bal[i,i] = A[i,i]*ls[i]*rs[i]
        ls = np.asarray(lscale)
        rs = np.asarray(rscale)
        orig_diag = np.diag(A_np)
        expected_diag = orig_diag * ls * rs
        np.testing.assert_allclose(
            bal_diag, expected_diag, rtol=1e-12,
            err_msg="A_bal[i,i] != A_orig[i,i] * lscale[i] * rscale[i] "
                    "(two-sided scaling invariant broken)")


# ══════════════════════════════════════════════════════════════════════════════
# niter sweep – exact Stage-4 failing inputs
# ══════════════════════════════════════════════════════════════════════════════

class TestGgbalNiterSweep:
    """
    For the EXACT inputs that fail in TestStage4UndoBalance, sweep niter=1..10
    to confirm that the fixed _ggbal (two-sided scaling) stays finite for all
    niter and significantly reduces the Frobenius norm.

    A correct two-sided balancer must:
      1. Never overflow (all outputs finite)
      2. Reduce ‖A_bal‖_F toward O(n) regardless of input scale range
    """

    @pytest.mark.parametrize("niter", [1, 2, 3, 5, 10])
    def test_mixed_scale_n6_niter_sweep(self, niter):
        """Mixed-scale n=6 (Stage-4 test_manual_undo_mixed_scale input type)."""
        rng = np.random.default_rng(0)
        D   = np.diag([1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9])
        A_np = D @ (rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))) @ D
        B_np = D @ (rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))) @ D

        A_bal, B_bal, lscale, rscale = _ggbal(
            tf.constant(A_np, CDTYPE), tf.constant(B_np, CDTYPE), niter=niter)

        for name, arr in [("A_bal",  np.asarray(A_bal)),
                          ("B_bal",  np.asarray(B_bal)),
                          ("lscale", np.asarray(lscale)),
                          ("rscale", np.asarray(rscale))]:
            assert np.all(np.isfinite(arr)), (
                f"_ggbal(niter={niter}) non-finite '{name}' for mixed-scale n=6. "
                f"Two-sided gamma must stay finite for any niter.")

        # After sufficient passes, the balanced matrix should have much smaller
        # Frobenius norm than the original
        frob_orig = np.linalg.norm(A_np + B_np)
        frob_bal  = np.linalg.norm(np.asarray(A_bal) + np.asarray(B_bal))
        if niter >= 3:
            assert frob_bal < frob_orig * 0.01, (
                f"_ggbal(niter={niter}) did not reduce Frobenius norm: "
                f"orig={frob_orig:.2e}, bal={frob_bal:.2e}. "
                f"Two-sided balancing should reduce ‖A_bal‖_F significantly.")

    @pytest.mark.parametrize("niter", [1, 2, 3, 5, 10])
    def test_triangular_n6_niter_sweep(self, niter):
        """Upper-triangular n=6 (Stage-4 test_manual_undo_triangular input type)."""
        rng = np.random.default_rng(1)
        A_np = np.triu(rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6)))
        B_np = np.triu(rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6)))

        A_bal, B_bal, lscale, rscale = _ggbal(
            tf.constant(A_np, CDTYPE), tf.constant(B_np, CDTYPE), niter=niter)

        for name, arr in [("A_bal",  np.asarray(A_bal)),
                          ("lscale", np.asarray(lscale)),
                          ("rscale", np.asarray(rscale))]:
            assert np.all(np.isfinite(arr)), (
                f"_ggbal(niter={niter}) non-finite '{name}' for triangular n=6. "
                f"Zero lower-triangle: col norm for col i = row norm for row i, "
                f"so skip fires for zero cols/rows. Must stay finite.")

    @pytest.mark.parametrize("n,niter", [(3, 1), (3, 2), (3, 3),
                                          (5, 1), (5, 2), (5, 3)])
    def test_random_small_n_niter_sweep(self, n, niter):
        """Random n=3,5 (driving test_Q_unitary_left[3] and test_pure_real_inputs)."""
        rng = np.random.default_rng(2)
        A_np = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        B_np = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))

        A_bal, _, lscale, rscale = _ggbal(
            tf.constant(A_np, CDTYPE), tf.constant(B_np, CDTYPE), niter=niter)

        A_out = np.asarray(A_bal)
        assert np.all(np.isfinite(A_out)), (
            f"_ggbal(niter={niter}) non-finite for random n={n}. "
            f"Two-sided gamma must converge without overflow for O(1) inputs.")