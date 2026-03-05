import numpy as np
import tensorflow as tf
import pytest

from qz_industrial import qz_decomposition, _ggbal, _gentry, CDTYPE, FDTYPE, _ggbal

# ── Test A: isolate _gentry directly ─────────────────────────────────────────
def test_gentry_indices():
    """
    Call _gentry with an n×n matrix and print the indices it tries to access.
    We want to catch the moment it generates row index == n.
    """
    for n in [2, 3]:
        M = tf.constant(
            np.random.randn(n, n) + 1j * np.random.randn(n, n),
            dtype=tf.complex128
        )
        print(f"\n--- n={n}, matrix shape {M.shape} ---")
        # Try calling _gentry for every valid (p, q) pair
        # A typical signature might be _gentry(M, p, q) or similar —
        # adjust to match yours
        for p in range(n):
            for q in range(n):
                try:
                    result = _gentry(M, p, q)   # adjust args as needed
                    print(f"  _gentry(M, {p}, {q}) → OK, result={result}")
                except Exception as e:
                    print(f"  _gentry(M, {p}, {q}) → ERROR: {e}")



# ── Test B: isolate _ggbal directly ──────────────────────────────────────────
def test_ggbal_simple():
    """
    Feed _ggbal the simplest possible 2×2 complex matrix and inspect
    intermediate values to find where NaN is produced.
    """
    n = 2
    np.random.seed(42)
    A = tf.constant(
        np.random.randn(n, n) + 1j * np.random.randn(n, n),
        dtype=tf.complex128
    )
    B = tf.constant(
        np.random.randn(n, n) + 1j * np.random.randn(n, n),
        dtype=tf.complex128
    )
    print("A =", A.numpy())
    print("B =", B.numpy())

    A_bal, B_bal, lscale, rscale = _ggbal(A, B)

    print("A_bal =", A_bal.numpy())
    print("B_bal =", B_bal.numpy())
    print("lscale =", lscale.numpy())
    print("rscale =", rscale.numpy())

    # Check for NaN
    for name, val in [("A_bal", A_bal), ("B_bal", B_bal),
                      ("lscale", lscale), ("rscale", rscale)]:
        if tf.reduce_any(tf.math.is_nan(tf.math.real(val))).numpy():
            print(f"  ⚠️  NaN detected in {name}")


# ── Test C: identity matrix pair (sanity check) ───────────────────────────────
def test_ggbal_identity():
    """
    The identity pair (I, I) should balance trivially: all scale factors = 1,
    no change to the matrices. If this also produces NaN, the bug is very early
    in _ggbal (e.g. in norm computation before any iteration).
    """
    n = 2
    I = tf.eye(n, dtype=tf.complex128)
    A_bal, B_bal, lscale, rscale = _ggbal(I, I)
    print("Identity pair test:")
    print("  lscale:", lscale.numpy())
    print("  rscale:", rscale.numpy())
    print("  A_bal:", A_bal.numpy())


"""
==================
Staged diagnostic tests for the three remaining failures:

  Failure A  test_Z_unitary_left[3]            -- Z is all-NaN for n=3
  Failure B  test_already_triangular_pair       -- outputs all-NaN for n=6 triangular
  Failure C  test_mixed_scale_rows_cols         -- wrong finite values for mixed-scale n=6

Reading order:  Stage 1 → Stage 2 → Stage 3 → Stage 4.
The FIRST stage that fails is where the bug lives:

  Stage 1 – _ggbal alone           (finite outputs + similarity property)
  Stage 2 – _hess_tri_wl alone     (finite outputs + reconstruction)
  Stage 3 – qz_decomposition with balance=False  (isolates QZ algorithm from balancing)
  Stage 4 – manual undo-balance    (verifies the arithmetic of undoing the scaling)

"""


from qz_industrial import (
    qz_decomposition, _ggbal, _hess_tri_wl,
    CDTYPE, FDTYPE, ConvergenceWarning,
)

# ── shared RNG (same seed as the main test suite) ────────────────────────────
RNG = np.random.default_rng(42)

def rand_cx(n):
    return RNG.standard_normal((n, n)) + 1j * RNG.standard_normal((n, n))


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1 — _ggbal in isolation
#
# What a failure here means:
#   _ggbal still diverges (Inf/NaN in scale vectors or balanced matrices).
#   Fix: check the sequential update loop in _ggbal.
# ══════════════════════════════════════════════════════════════════════════════

class TestStage1Ggbal:

    @pytest.mark.parametrize("n", [2, 3, 6])
    def test_outputs_finite_random(self, n):
        """All four outputs of _ggbal must be finite (no Inf, no NaN)."""
        A = tf.constant(rand_cx(n), dtype=CDTYPE)
        B = tf.constant(rand_cx(n), dtype=CDTYPE)
        A_bal, B_bal, lscale, rscale = _ggbal(A, B)
        for name, arr in [
            ("A_bal",  np.asarray(A_bal)),
            ("B_bal",  np.asarray(B_bal)),
            ("lscale", np.asarray(lscale)),
            ("rscale", np.asarray(rscale)),
        ]:
            assert np.all(np.isfinite(arr)), \
                f"_ggbal produced non-finite '{name}' for n={n}:\n{arr}"

    @pytest.mark.parametrize("n", [2, 3, 6])
    def test_similarity_property_random(self, n):
        """
        Balancing is a similarity transform:
            inv(diag(lscale)) @ A_bal @ inv(diag(rscale))  ==  A_orig
        """
        A_np = rand_cx(n)
        A_bal, _, lscale, rscale = _ggbal(
            tf.constant(A_np, CDTYPE),
            tf.constant(rand_cx(n), CDTYPE))
        DL = np.diag(np.asarray(lscale))
        DR = np.diag(np.asarray(rscale))
        A_rec = np.linalg.inv(DL) @ np.asarray(A_bal) @ np.linalg.inv(DR)
        np.testing.assert_allclose(A_rec, A_np, rtol=1e-10,
            err_msg=f"_ggbal similarity broken for n={n}")

    def test_outputs_finite_mixed_scale(self):
        """Mixed-scale matrix (spans 1e-6 … 1e9): _ggbal must be finite."""
        n = 6
        D   = np.diag([1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9])
        A_s = D @ rand_cx(n) @ D
        B_s = D @ rand_cx(n) @ D
        A_bal, B_bal, lscale, rscale = _ggbal(
            tf.constant(A_s, CDTYPE), tf.constant(B_s, CDTYPE))
        for name, arr in [
            ("A_bal",  np.asarray(A_bal)),
            ("lscale", np.asarray(lscale)),
            ("rscale", np.asarray(rscale)),
        ]:
            assert np.all(np.isfinite(arr)), \
                f"_ggbal mixed-scale output '{name}' non-finite:\n{arr}"

    def test_similarity_property_mixed_scale(self):
        """Mixed-scale: similarity transform must still be exact."""
        n = 6
        D   = np.diag([1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9])
        A_np = D @ rand_cx(n) @ D
        A_bal, _, lscale, rscale = _ggbal(
            tf.constant(A_np, CDTYPE),
            tf.constant(D @ rand_cx(n) @ D, CDTYPE))
        DL = np.diag(np.asarray(lscale))
        DR = np.diag(np.asarray(rscale))
        A_rec = np.linalg.inv(DL) @ np.asarray(A_bal) @ np.linalg.inv(DR)
        np.testing.assert_allclose(A_rec, A_np, rtol=1e-10,
            err_msg="_ggbal similarity broken for mixed-scale n=6")

    def test_outputs_finite_triangular(self):
        """Already-triangular pair: _ggbal must not produce NaN."""
        n = 6
        A = np.triu(rand_cx(n))
        B = np.triu(rand_cx(n))
        A_bal, B_bal, lscale, rscale = _ggbal(
            tf.constant(A, CDTYPE), tf.constant(B, CDTYPE))
        for name, arr in [
            ("A_bal",  np.asarray(A_bal)),
            ("lscale", np.asarray(lscale)),
            ("rscale", np.asarray(rscale)),
        ]:
            assert np.all(np.isfinite(arr)), \
                f"_ggbal triangular output '{name}' non-finite:\n{arr}"


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2 — _hess_tri_wl in isolation
#
# Prerequisite: Stage 1 passes.
# What a failure here means:
#   _hess_tri_wl produces NaN even before the QZ iteration starts.
#   Fix: inspect the Householder / RQ steps for n=3 and n=6.
# ══════════════════════════════════════════════════════════════════════════════

class TestStage2HessTri:

    @pytest.mark.parametrize("n", [2, 3, 6])
    def test_outputs_finite_random(self, n):
        """H, T, Q, Z from _hess_tri_wl must all be finite."""
        H, T, Q, Z = _hess_tri_wl(
            tf.constant(rand_cx(n), CDTYPE),
            tf.constant(rand_cx(n), CDTYPE))
        for name, arr in [("H", np.asarray(H)), ("T", np.asarray(T)),
                          ("Q", np.asarray(Q)), ("Z", np.asarray(Z))]:
            assert np.all(np.isfinite(arr)), \
                f"_hess_tri_wl '{name}' non-finite for n={n}:\n{arr}"

    @pytest.mark.parametrize("n", [2, 3, 6])
    def test_reconstruct_A(self, n):
        """Q @ H @ Z^H  must equal the original A."""
        A_np = rand_cx(n)
        H, T, Q, Z = _hess_tri_wl(
            tf.constant(A_np, CDTYPE),
            tf.constant(rand_cx(n), CDTYPE))
        Q_np, H_np, Z_np = np.asarray(Q), np.asarray(H), np.asarray(Z)
        np.testing.assert_allclose(Q_np @ H_np @ Z_np.conj().T, A_np,
            atol=1e-10, err_msg=f"Q H Z^H ≠ A for n={n}")

    @pytest.mark.parametrize("n", [2, 3, 6])
    def test_T_upper_triangular(self, n):
        """T must be upper-triangular after Hessenberg-triangular reduction."""
        _, T, _, _ = _hess_tri_wl(
            tf.constant(rand_cx(n), CDTYPE),
            tf.constant(rand_cx(n), CDTYPE))
        T_np = np.asarray(T)
        assert np.all(np.isfinite(T_np)), f"T non-finite for n={n}"
        np.testing.assert_allclose(np.tril(T_np, k=-1), np.zeros((n, n)),
            atol=1e-10, err_msg=f"T not upper-triangular for n={n}")

    def test_finite_for_triangular_input(self):
        """
        Already-triangular pair fed into _hess_tri_wl must not produce NaN.
        This is the exact precondition for test_already_triangular_pair.
        """
        n = 6
        A = np.triu(rand_cx(n))
        B = np.triu(rand_cx(n))
        H, T, Q, Z = _hess_tri_wl(
            tf.constant(A, CDTYPE), tf.constant(B, CDTYPE))
        for name, arr in [("H", np.asarray(H)), ("T", np.asarray(T)),
                          ("Q", np.asarray(Q)), ("Z", np.asarray(Z))]:
            assert np.all(np.isfinite(arr)), \
                f"_hess_tri_wl '{name}' non-finite for triangular n=6 input"


# ══════════════════════════════════════════════════════════════════════════════
# Stage 3 — qz_decomposition with balance=False
#
# Prerequisite: Stage 2 passes.
# With balance=False, _ggbal and the undo step are both skipped entirely.
#
# What a failure here means:
#   The bug is inside _qz_iters (the Francis QZ iteration itself), not in
#   the balancing code.
# What a pass here means:
#   The QZ iteration is correct; the bug is in _ggbal or the undo step.
#   Proceed to Stage 4.
#
# Using @pytest.mark.filterwarnings("error::ConvergenceWarning") turns any
# non-convergence into a hard test failure so it cannot be silently ignored.
# ══════════════════════════════════════════════════════════════════════════════

class TestStage3NoBalance:

    @pytest.mark.filterwarnings("error::ConvergenceWarning")
    @pytest.mark.parametrize("n", [3, 6])
    def test_no_nan_random(self, n):
        """balance=False must produce finite results for random n×n."""
        A, B = rand_cx(n), rand_cx(n)
        result = qz_decomposition(A, B, balance=False)
        for name, arr in [("Q",  np.asarray(result.Q)),
                          ("Z",  np.asarray(result.Z)),
                          ("AA", np.asarray(result.AA)),
                          ("BB", np.asarray(result.BB))]:
            assert np.all(np.isfinite(arr)), \
                f"balance=False: '{name}' non-finite for n={n}"

    @pytest.mark.filterwarnings("error::ConvergenceWarning")
    @pytest.mark.parametrize("n", [3, 6])
    def test_reconstruct_balance_false(self, n):
        """Q @ AA @ Z^H == A_orig with balance=False."""
        A, B = rand_cx(n), rand_cx(n)
        result = qz_decomposition(A, B, balance=False)
        Q  = np.asarray(result.Q)
        Z  = np.asarray(result.Z)
        AA = np.asarray(result.AA)
        np.testing.assert_allclose(Q @ AA @ Z.conj().T, A, atol=1e-10,
            err_msg=f"balance=False reconstruction failed for n={n}")

    @pytest.mark.filterwarnings("error::ConvergenceWarning")
    def test_triangular_no_nan_balance_false(self):
        """Already-triangular pair with balance=False must not produce NaN."""
        n = 6
        A, B = np.triu(rand_cx(n)), np.triu(rand_cx(n))
        result = qz_decomposition(A, B, balance=False)
        AA = np.asarray(result.AA)
        assert np.all(np.isfinite(AA)), \
            "NaN in AA for triangular pair with balance=False"

    @pytest.mark.filterwarnings("error::ConvergenceWarning")
    def test_mixed_scale_balance_false(self):
        """
        Mixed-scale matrix with balance=False.
        Accuracy may be lower (no preconditioning) but must not be wildly wrong.
        """
        n = 6
        D   = np.diag([1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9])
        A   = D @ rand_cx(n) @ D
        B   = D @ rand_cx(n) @ D
        result = qz_decomposition(A, B, balance=False)
        Q  = np.asarray(result.Q)
        Z  = np.asarray(result.Z)
        AA = np.asarray(result.AA)
        # Loose tolerance: without balancing, accuracy degrades for badly-scaled inputs
        np.testing.assert_allclose(Q @ AA @ Z.conj().T, A, rtol=1e-4,
            err_msg="Mixed-scale balance=False reconstruction wildly wrong")


# ══════════════════════════════════════════════════════════════════════════════
# Stage 4 — Manual undo-balance verification
#
# Prerequisite: Stage 3 passes.
# Reproduces exactly what _qz_core does when balance=True:
#   (1) Apply _ggbal to get A_bal = D_L @ A @ D_R
#   (2) Run QZ on A_bal with balance=False
#   (3) Undo: Q_ret = diag(1/lscale) @ Q_bal,  Z_ret = diag(1/rscale) @ Z_bal
#   (4) Check Q_ret @ AA @ Z_ret^H == A_orig
#
# What a failure here means:
#   The undo formula or its TF implementation in _qz_core is wrong.
#   Fix: re-examine the index conventions (row-scaling vs. col-scaling) or
#   the broadcast expression in _qz_core.
# ══════════════════════════════════════════════════════════════════════════════

class TestStage4UndoBalance:

    @pytest.mark.parametrize("n", [3, 6])
    def test_manual_undo_random(self, n):
        """
        Manual pipeline: _ggbal → QZ(balance=False) → undo → reconstruct.
        Must give Q_ret @ AA @ Z_ret^H == A_orig.
        """
        A_np, B_np = rand_cx(n), rand_cx(n)
        A_bal, B_bal, lscale, rscale = _ggbal(
            tf.constant(A_np, CDTYPE), tf.constant(B_np, CDTYPE))
        ls = np.asarray(lscale)
        rs = np.asarray(rscale)

        res   = qz_decomposition(np.asarray(A_bal), np.asarray(B_bal),
                                 balance=False)
        Q_bal = np.asarray(res.Q)
        Z_bal = np.asarray(res.Z)
        AA    = np.asarray(res.AA)

        # Undo: row-scale Q by 1/lscale,  row-scale Z by 1/rscale
        Q_ret = (1.0 / ls)[:, np.newaxis] * Q_bal
        Z_ret = (1.0 / rs)[:, np.newaxis] * Z_bal

        np.testing.assert_allclose(Q_ret @ AA @ Z_ret.conj().T, A_np,
            atol=1e-9,
            err_msg=f"Manual undo-balance failed for n={n}")

    def test_manual_undo_mixed_scale(self):
        """
        Mixed-scale matrix: manual undo must recover A_orig accurately.
        This is the exact scenario that drives test_mixed_scale_rows_cols.
        """
        n = 6
        D    = np.diag([1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9])
        A_np = D @ rand_cx(n) @ D
        B_np = D @ rand_cx(n) @ D

        A_bal, B_bal, lscale, rscale = _ggbal(
            tf.constant(A_np, CDTYPE), tf.constant(B_np, CDTYPE))
        ls = np.asarray(lscale)
        rs = np.asarray(rscale)

        res   = qz_decomposition(np.asarray(A_bal), np.asarray(B_bal),
                                 balance=False)
        Q_bal = np.asarray(res.Q)
        Z_bal = np.asarray(res.Z)
        AA    = np.asarray(res.AA)

        Q_ret = (1.0 / ls)[:, np.newaxis] * Q_bal
        Z_ret = (1.0 / rs)[:, np.newaxis] * Z_bal

        np.testing.assert_allclose(Q_ret @ AA @ Z_ret.conj().T, A_np,
            rtol=1e-8,
            err_msg="Manual undo-balance failed for mixed-scale n=6")

    def test_manual_undo_triangular(self):
        """
        Already-triangular pair: manual undo must not produce NaN or
        reconstruction error.
        """
        n = 6
        A_np, B_np = np.triu(rand_cx(n)), np.triu(rand_cx(n))

        A_bal, B_bal, lscale, rscale = _ggbal(
            tf.constant(A_np, CDTYPE), tf.constant(B_np, CDTYPE))
        ls = np.asarray(lscale)
        rs = np.asarray(rscale)

        res   = qz_decomposition(np.asarray(A_bal), np.asarray(B_bal),
                                 balance=False)
        Q_bal = np.asarray(res.Q)
        Z_bal = np.asarray(res.Z)
        AA    = np.asarray(res.AA)

        Q_ret = (1.0 / ls)[:, np.newaxis] * Q_bal
        Z_ret = (1.0 / rs)[:, np.newaxis] * Z_bal

        recon = Q_ret @ AA @ Z_ret.conj().T
        assert np.all(np.isfinite(recon)), \
            "NaN in manual undo reconstruction for triangular pair"
        np.testing.assert_allclose(recon, A_np, atol=1e-10,
            err_msg="Manual undo-balance failed for triangular pair")



