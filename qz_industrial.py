# qz_industrial.py
# ══════════════════════════════════════════════════════════════════════════════
# Industrial-grade TensorFlow QZ Decomposition
#
# FIX HISTORY
# ──────────────────────────────────────────────────────────────────────────────
#  FIX-37 (this file)
#         Full revert of all three FIX-36 changes.  Root-cause analysis:
#
#         FIX-36 CHANGE 1 — aed_freq auto = max(1, aw//4)  [REVERTED]
#         ─────────────────────────────────────────────────────────────
#         For n=16 (aw=8) and n=20 (aw=10) the AED window covers ≥50% of
#         the active subproblem.  AED is the *primary convergence mechanism*
#         for these sizes, not merely an optimisation.  Calling it every
#         other iteration (aed_freq=2) cuts deflation opportunities in half;
#         because convergence depends on an unbroken sequence of AED-driven
#         deflations, the algorithm stalls for many more exc_period cycles.
#         Observed regressions: n=16: 35× → 3819× (100×), n=20: 38× → 11474×
#         (300×).  For n=32 the 2× AED reduction also caused a 2× slowdown
#         (1397× → 2965×) despite K=6 offsetting some of that.
#         FIX-37: revert aed_freq to always 1.  Public API default restored
#         to aed_freq=1.  Auto-aed_freq logic removed from _qz_iters.
#
#         FIX-36 CHANGE 2 — K=6 for n ≥ 32  [REVERTED]
#         ────────────────────────────────────────────────
#         With aed_freq=2 absent as a safety net, K=6 produced a more
#         poorly-conditioned initial vector (6 consecutive matvecs through
#         a potentially near-singular 7×7 block), generating less effective
#         shifts.  n=32 tf_min jumped from 48 ms (FIX-33) to 3913 ms (FIX-36)
#         even for easy seeds.  With aed_freq=1 the interaction might be
#         benign, but the benefit is unproven and the risk is non-trivial.
#         FIX-37: revert _auto_n_shifts to K=4 for all n ≥ 16.
#
#         FIX-36 CHANGE 3 — exc_period = max(n, 4)  [REVERTED]
#         ───────────────────────────────────────────────────────
#         More-frequent exceptional shifts interact negatively with halved
#         AED frequency: exceptional shifts reset the stagnation counter but
#         cannot substitute for AED-driven deflation, lengthening rather than
#         shortening stall cycles.  No standalone benefit was observed.
#         FIX-37: revert exc_period to max(2*n, 4).
#
#         NET RESULT
#         ───────────
#         FIX-37 is identical to FIX-33, which passed all 8 tests cleanly.
#         Three functions restored to their FIX-33 state:
#           _auto_n_shifts   — K=4 for all n ≥ 16
#           _qz_iters        — exc_period max(2n,4); aed_freq = max(1, int(arg))
#           qz_decomposition / qz_decomposition_batch — aed_freq default = 1
#
#  FIX-36 aed_freq/K/exc_period triple regression; fully reverted in FIX-37.
#  FIX-35 aw+_zero_coupling change broke n=32 correctness; reverted in FIX-36.
#  FIX-34 n_shifts 0→-1 for inner window broke n=16/n=20; reverted.
#  FIX-33 Performance / correctness: FIX-31/32 regression fixed.
#  FIX-32 Dual AED window — did not solve problem; reverted in FIX-33.
#  FIX-31 Performance: AED window too small for n = 20 and n = 32.
#  FIX-30 XLA-incompatible dynamic-shape ops in band-restricted H/T updates.
#  FIX-29d One-line dtype typo fix in _qz_step.
#  FIX-29c Three autograph rank-1 matmul fixes.
#  FIX-29b  Two compile-time correctness patches.
#  FIX-29  H/T Band-Restricted Updates.
#  FIX-28  WY Panel-Blocked Q/Z Accumulation.
#  FIX-27  Multi-Shift Francis QZ (K-shift Householder bulge chasing).
#  FIX-26  Aggressive Early Deflation (AED window QZ).
#  FIX-25  K-blocked Q/Z rotation accumulation (K_BLOCK=16).
#  FIX-24  Eliminate tf.transpose from _rot_R.
#  FIX-23  jit_compile=True default.
#  FIX-22  Revert _double_step prescribed-shift mode.
#  FIX-21  Revert _hess_tri_wl to Python for-loop.
#  FIX-20  _ggbal while_loop, vectorised cleanup.
#  FIX-19  Double-step prescribed shifts; cleanup tol √ε.
#  FIX-18  Overflow-safe _real_norm; sweeps→1000.
#  FIX-17  Norm equalization + global power-of-2 pre-scaling.
#  FIX-16  get_concrete_function() cache.
#  FIX-15  LAPACK-style direct undo-balance; backward-error metric.
#  FIX-13  QR+RQ undo.
#  FIX-11  _ggbal two-sided scaling.
#  FIX-9   _hess_tri_wl Python for-loops only.
#  FIX-7   _real_norm in float64.
#  FIX-2   Typo dypte= → dtype=.
# ══════════════════════════════════════════════════════════════════════════════

import functools
import warnings
from typing import NamedTuple

import tensorflow as tf

# ── Global dtype constants ────────────────────────────────────────────────────
CDTYPE = tf.complex128
FDTYPE = tf.float64

_ZERO_C  = tf.constant(0.0 + 0.0j, dtype=CDTYPE)
_ONE_C   = tf.constant(1.0 + 0.0j, dtype=CDTYPE)
_TWO_C   = tf.constant(2.0 + 0.0j, dtype=CDTYPE)
_HALF_C  = tf.constant(0.5 + 0.0j, dtype=CDTYPE)
_FOUR_C  = tf.constant(4.0 + 0.0j, dtype=CDTYPE)
_ZERO_F  = tf.constant(0.0,         dtype=FDTYPE)
_ONE_F   = tf.constant(1.0,         dtype=FDTYPE)
_TWO_F   = tf.constant(2.0,         dtype=FDTYPE)
_EPS_F   = tf.constant(2.22e-16,    dtype=FDTYPE)
_SFMIN   = tf.constant(1e-290,      dtype=FDTYPE)

# ── Blocking constants ────────────────────────────────────────────────────────
K_BLOCK: int = 16   # FIX-25: rotation accumulation block width


# ══════════════════════════════════════════════════════════════════════════════
# §1  Structured return type
# ══════════════════════════════════════════════════════════════════════════════

class QZResult(NamedTuple):
    Q:                tf.Tensor
    Z:                tf.Tensor
    AA:               tf.Tensor
    BB:               tf.Tensor
    converged:        tf.Tensor
    n_iters:          tf.Tensor
    backward_error_A: tf.Tensor
    backward_error_B: tf.Tensor


class ConvergenceWarning(UserWarning):
    pass


# ══════════════════════════════════════════════════════════════════════════════
# §2  Input Validation
# ══════════════════════════════════════════════════════════════════════════════

def _validate_inputs(A, B) -> int:
    A = tf.cast(A, CDTYPE) if hasattr(A, 'dtype') else tf.constant(A, CDTYPE)
    B = tf.cast(B, CDTYPE) if hasattr(B, 'dtype') else tf.constant(B, CDTYPE)
    if len(A.shape) != 2:
        raise ValueError(f"A must be 2-D, got shape {A.shape}.")
    if len(B.shape) != 2:
        raise ValueError(f"B must be 2-D, got shape {B.shape}.")
    nA, mA = int(A.shape[0]), int(A.shape[1])
    nB, mB = int(B.shape[0]), int(B.shape[1])
    if nA != mA:
        raise ValueError(f"A must be square, got ({nA},{mA}).")
    if nB != mB:
        raise ValueError(f"B must be square, got ({nB},{mB}).")
    if nA != nB:
        raise ValueError("A and B must have the same size.")
    if nA < 1:
        raise ValueError(f"n must be >= 1, got n={nA}.")
    if not tf.math.reduce_all(tf.math.is_finite(tf.math.real(A))):
        raise ValueError("A contains NaN/Inf (real part).")
    if not tf.math.reduce_all(tf.math.is_finite(tf.math.imag(A))):
        raise ValueError("A contains NaN/Inf (imag part).")
    if not tf.math.reduce_all(tf.math.is_finite(tf.math.real(B))):
        raise ValueError("B contains NaN/Inf (real part).")
    if not tf.math.reduce_all(tf.math.is_finite(tf.math.imag(B))):
        raise ValueError("B contains NaN/Inf (imag part).")
    return nA


# ══════════════════════════════════════════════════════════════════════════════
# §3  Dynamic-index helpers
# ══════════════════════════════════════════════════════════════════════════════

def _gentry(matrix, i, j):
    n   = tf.shape(matrix)[0]
    i_s = tf.minimum(tf.cast(i, tf.int32), n - 1)
    j_s = tf.cast(j, tf.int32)
    return tf.gather_nd(matrix, tf.stack([i_s, j_s]))


def _sentry(M, i, j, v):
    idx = tf.reshape(
        tf.stack([tf.cast(i, tf.int32), tf.cast(j, tf.int32)]), (1, 2))
    return tf.tensor_scatter_nd_update(
        M, idx, tf.expand_dims(tf.cast(v, CDTYPE), 0))


# ══════════════════════════════════════════════════════════════════════════════
# §4  Overflow-safe real norm
# ══════════════════════════════════════════════════════════════════════════════

def _real_norm(x):
    x_c      = tf.cast(x, CDTYPE)
    abs_vals = tf.cast(tf.math.abs(x_c), FDTYPE)
    max_val  = tf.reduce_max(abs_vals)
    safe_max = tf.maximum(max_val, _SFMIN)
    scaled   = abs_vals / safe_max
    return safe_max * tf.math.sqrt(tf.reduce_sum(scaled * scaled))


# ══════════════════════════════════════════════════════════════════════════════
# §5  RQ Decomposition
# ══════════════════════════════════════════════════════════════════════════════

def _rq(M):
    M  = tf.cast(M, CDTYPE)
    Mf = tf.reverse(tf.linalg.adjoint(M), axis=[0, 1])
    Qf, Rf = tf.linalg.qr(Mf)
    R = tf.reverse(tf.linalg.adjoint(Rf), axis=[0, 1])
    Q = tf.reverse(tf.linalg.adjoint(Qf), axis=[0, 1])
    return R, Q


# ══════════════════════════════════════════════════════════════════════════════
# §6  Givens Rotation Primitives
# ══════════════════════════════════════════════════════════════════════════════

def _cs(a, b):
    a  = tf.cast(a, CDTYPE);  b = tf.cast(b, CDTYPE)
    aa = tf.cast(tf.math.abs(a), FDTYPE)
    ab = tf.cast(tf.math.abs(b), FDTYPE)
    scale   = tf.maximum(aa, ab)
    sc_safe = tf.maximum(scale, _SFMIN)
    r_norm  = tf.math.sqrt((aa/sc_safe)**2 + (ab/sc_safe)**2)
    r       = r_norm * sc_safe
    r_safe  = tf.maximum(r, _SFMIN)
    c       = aa / r_safe
    aa_cs   = tf.cast(tf.maximum(aa, _SFMIN), CDTYPE)
    phase_a = a / aa_cs
    s       = tf.where(aa > _ZERO_F,
                       phase_a * tf.math.conj(b) / tf.cast(r_safe, CDTYPE),
                       b / tf.cast(r_safe, CDTYPE))
    near_zero = scale < _SFMIN
    c = tf.where(near_zero, _ONE_F,  c)
    s = tf.where(near_zero, _ZERO_C, s)
    return c, s


def _rot_L(M, c, s, i, j):
    i  = tf.cast(i, tf.int32);  j = tf.cast(j, tf.int32)
    cc = tf.cast(c, CDTYPE)
    rows = tf.gather(M, tf.stack([i, j]))
    ri = rows[0];  rj = rows[1]
    ni = cc * ri + s * rj
    nj = -tf.math.conj(s) * ri + cc * rj
    return tf.tensor_scatter_nd_update(
        M, tf.stack([i, j])[:, tf.newaxis], tf.stack([ni, nj]))


def _rot_R(M, c, s, i, j):
    i  = tf.cast(i, tf.int32);  j = tf.cast(j, tf.int32)
    cc = tf.cast(c, CDTYPE)
    n_m = tf.shape(M)[0]
    ci_cj = tf.gather(M, tf.stack([i, j]), axis=1)
    ci = ci_cj[:, 0];  cj = ci_cj[:, 1]
    ni   = cc * ci - tf.math.conj(s) * cj
    nj   = s  * ci + cc              * cj
    rows  = tf.cast(tf.range(n_m), tf.int32)
    idx_i = tf.stack([rows, tf.fill([n_m], i)], axis=1)
    idx_j = tf.stack([rows, tf.fill([n_m], j)], axis=1)
    return tf.tensor_scatter_nd_update(
        M,
        tf.concat([idx_i, idx_j], axis=0),
        tf.concat([ni,    nj   ], axis=0))


def _rot_R_small(M, c, s, i: int, j: int):
    cc = tf.cast(c, CDTYPE)
    ci = M[:, i];  cj = M[:, j]
    ni = cc * ci - tf.math.conj(s) * cj
    nj = s  * ci + cc              * cj
    n_m   = tf.shape(M)[0]
    rows  = tf.cast(tf.range(n_m), tf.int32)
    idx_i = tf.stack([rows, tf.fill([n_m], tf.constant(i, tf.int32))], axis=1)
    idx_j = tf.stack([rows, tf.fill([n_m], tf.constant(j, tf.int32))], axis=1)
    return tf.tensor_scatter_nd_update(
        M,
        tf.concat([idx_i, idx_j], axis=0),
        tf.concat([ni, nj], axis=0))


# ══════════════════════════════════════════════════════════════════════════════
# §7  Matrix Pair Balancing
# ══════════════════════════════════════════════════════════════════════════════

def _ggbal(A, B, niter: int = 5):
    n_static = int(A.shape[0])
    n_dyn    = tf.constant(n_static, tf.int32)
    A = tf.cast(A, CDTYPE);  B = tf.cast(B, CDTYPE)
    lscale = tf.ones([n_static], FDTYPE)
    rscale = tf.ones([n_static], FDTYPE)
    log2_c = tf.math.log(tf.constant(2.0, FDTYPE))
    sfmin  = tf.constant(2.0 ** -300, FDTYPE)
    sfmax  = tf.constant(2.0 **  300, FDTYPE)
    one_f  = tf.constant(1.0, FDTYPE)
    two_f  = tf.constant(2.0, FDTYPE)
    half_f = tf.constant(0.5, FDTYPE)
    off_mask = (tf.ones([n_static, n_static], dtype=FDTYPE)
                - tf.eye(n_static, dtype=FDTYPE))

    def _inner_body(i, A, B, lscale, rscale):
        AB_abs   = tf.cast(tf.math.abs(A) + tf.math.abs(B), FDTYPE) * off_mask
        row_norm = tf.reduce_sum(tf.gather(AB_abs, i))
        col_norm = tf.reduce_sum(tf.gather(tf.transpose(AB_abs), i))
        skip  = tf.logical_or(row_norm < sfmin, col_norm < sfmin)
        row_s = tf.maximum(row_norm, sfmin);  col_s = tf.maximum(col_norm, sfmin)
        log2_gL = tf.math.log(row_s) / log2_c * half_f
        gamma_L = tf.math.pow(two_f, tf.math.round(log2_gL))
        gamma_L = tf.where(skip, one_f, gamma_L)
        gamma_L = tf.clip_by_value(gamma_L, sfmin, sfmax)
        log2_gR = tf.math.log(col_s) / log2_c * half_f
        gamma_R = tf.math.pow(two_f, tf.math.round(log2_gR))
        gamma_R = tf.where(skip, one_f, gamma_R)
        gamma_R = tf.clip_by_value(gamma_R, sfmin, sfmax)
        gL_inv = tf.cast(one_f / gamma_L, CDTYPE)
        gR_inv = tf.cast(one_f / gamma_R, CDTYPE)
        i_idx = tf.reshape(tf.cast(i, tf.int32), [1, 1])
        row_scale = tf.tensor_scatter_nd_update(
            tf.ones([n_static], CDTYPE), i_idx, tf.reshape(gL_inv, [1]))
        col_scale = tf.tensor_scatter_nd_update(
            tf.ones([n_static], CDTYPE), i_idx, tf.reshape(gR_inv, [1]))
        A = A * row_scale[:, tf.newaxis] * col_scale[tf.newaxis, :]
        B = B * row_scale[:, tf.newaxis] * col_scale[tf.newaxis, :]
        lscale_i = tf.gather(lscale, i)
        rscale_i = tf.gather(rscale, i)
        lscale = tf.tensor_scatter_nd_update(
            lscale, i_idx, tf.reshape(lscale_i / gamma_L, [1]))
        rscale = tf.tensor_scatter_nd_update(
            rscale, i_idx, tf.reshape(rscale_i / gamma_R, [1]))
        return i + 1, A, B, lscale, rscale

    _inner_spec = [
        tf.TensorSpec([],                   tf.int32),
        tf.TensorSpec([n_static, n_static], CDTYPE),
        tf.TensorSpec([n_static, n_static], CDTYPE),
        tf.TensorSpec([n_static],           FDTYPE),
        tf.TensorSpec([n_static],           FDTYPE),
    ]

    def _outer_body(it, A, B, lscale, rscale):
        _, A, B, lscale, rscale = tf.while_loop(
            lambda i, *_: i < n_dyn,
            _inner_body,
            [tf.constant(0, tf.int32), A, B, lscale, rscale],
            shape_invariants=_inner_spec,
            maximum_iterations=n_static)
        return it + 1, A, B, lscale, rscale

    _outer_spec = [tf.TensorSpec([], tf.int32)] + _inner_spec[1:]
    _, A, B, lscale, rscale = tf.while_loop(
        lambda it, *_: it < niter,
        _outer_body,
        [tf.constant(0, tf.int32), A, B, lscale, rscale],
        shape_invariants=_outer_spec,
        maximum_iterations=niter)
    return A, B, lscale, rscale


# ══════════════════════════════════════════════════════════════════════════════
# §8  Hessenberg-triangular reduction
# ══════════════════════════════════════════════════════════════════════════════

def _hess_tri_wl(A_in, B_in):
    A_in = tf.cast(A_in, CDTYPE);  B_in = tf.cast(B_in, CDTYPE)
    n_s  = int(A_in.shape[0])
    Q0, T = tf.linalg.qr(B_in)
    H  = tf.linalg.adjoint(Q0) @ A_in
    Qv = Q0
    Zv = tf.eye(n_s, dtype=CDTYPE)

    for k in range(n_s - 2):
        k1 = k + 1
        x      = H[k1:, k]
        nrm    = _real_norm(x)
        x0     = x[0]
        abs_x0 = tf.cast(tf.math.abs(x0), FDTYPE)
        phase  = tf.where(abs_x0 > _SFMIN,
                          x0 / tf.cast(tf.maximum(abs_x0, _SFMIN), CDTYPE),
                          _ONE_C)
        alpha  = -phase * tf.cast(tf.maximum(nrm, _SFMIN), CDTYPE)
        e1     = tf.concat([tf.ones([1], CDTYPE),
                             tf.zeros([n_s - k1 - 1], CDTYPE)], axis=0)
        u_raw  = x - alpha * e1
        u_nrm  = tf.cast(tf.maximum(_real_norm(u_raw), _SFMIN), CDTYPE)
        u      = u_raw / u_nrm
        gate   = tf.cast(nrm >= _SFMIN, CDTYPE)

        H_sub   = H[k1:, :]
        coeff_H = tf.einsum('i,ij->j', tf.math.conj(u), H_sub)
        H_sub   = H_sub - gate * _TWO_C * u[:, tf.newaxis] * coeff_H[tf.newaxis, :]
        H       = tf.concat([H[:k1, :], H_sub], axis=0)
        T_sub   = T[k1:, :]
        coeff_T = tf.einsum('i,ij->j', tf.math.conj(u), T_sub)
        T_sub   = T_sub - gate * _TWO_C * u[:, tf.newaxis] * coeff_T[tf.newaxis, :]
        T       = tf.concat([T[:k1, :], T_sub], axis=0)
        Q_sub   = Qv[:, k1:]
        coeff_Q = tf.einsum('ij,j->i', Q_sub, u)
        Q_sub   = Q_sub - gate * _TWO_C * coeff_Q[:, tf.newaxis] * tf.math.conj(u)[tf.newaxis, :]
        Qv      = tf.concat([Qv[:, :k1], Q_sub], axis=1)

        T_sub2      = T[k1:, k1:]
        R_sub, Q_rq = _rq(T_sub2)
        Qh          = tf.linalg.adjoint(Q_rq)
        H  = tf.concat([H[:, :k1],  H[:, k1:]  @ Qh], axis=1)
        T_top = tf.concat([T[:k1, :k1], T[:k1, k1:] @ Qh], axis=1)
        T_bot = tf.concat([T[k1:, :k1], R_sub], axis=1)
        T     = tf.concat([T_top, T_bot], axis=0)
        Zv    = tf.concat([Zv[:, :k1], Zv[:, k1:] @ Qh], axis=1)

    return H, T, Qv, Zv


# ══════════════════════════════════════════════════════════════════════════════
# §9  Periodic Re-orthogonalisation
# ══════════════════════════════════════════════════════════════════════════════

def _reorthogonalize(Q, Z):
    Q_orth, _ = tf.linalg.qr(Q)
    Z_orth, _ = tf.linalg.qr(Z)
    return Q_orth, Z_orth


# ══════════════════════════════════════════════════════════════════════════════
# §10  Wilkinson Shift Utilities
# ══════════════════════════════════════════════════════════════════════════════

def _wilkinson_shift(H, T, hi):
    hi  = tf.cast(hi, tf.int32)
    a11 = _gentry(H, hi-2, hi-2);  a12 = _gentry(H, hi-2, hi-1)
    a21 = _gentry(H, hi-1, hi-2);  a22 = _gentry(H, hi-1, hi-1)
    b11 = _gentry(T, hi-2, hi-2);  b12 = _gentry(T, hi-2, hi-1)
    b22 = _gentry(T, hi-1, hi-1)
    T_sc = tf.maximum(
        tf.maximum(tf.cast(tf.math.abs(b11), FDTYPE),
                   tf.cast(tf.math.abs(b22), FDTYPE)), _SFMIN)
    near_sing = tf.logical_or(
        tf.cast(tf.math.abs(b11), FDTYPE) < tf.constant(1e-15, FDTYPE) * T_sc,
        tf.cast(tf.math.abs(b22), FDTYPE) < tf.constant(1e-15, FDTYPE) * T_sc)

    def _singular():
        return tf.cast(a22, CDTYPE)

    def _nonsingular():
        _eps_c = tf.constant(1e-300 + 0j, CDTYPE)
        b11s  = tf.where(tf.cast(tf.math.abs(b11), FDTYPE) < _SFMIN, _eps_c, b11)
        b22s  = tf.where(tf.cast(tf.math.abs(b22), FDTYPE) < _SFMIN, _eps_c, b22)
        t11   = a11 / b11s;  t12 = (a12 - b12 * a22 / b22s) / b11s;  t22 = a22 / b22s
        tr    = t11 + t22
        disc  = (t11 - t22) ** 2 + _FOUR_C * t12 * a21
        sq    = tf.math.sqrt(disc)
        s1    = (tr + sq) * _HALF_C;  s2 = (tr - sq) * _HALF_C
        d1    = tf.cast(tf.math.abs(s1 - t22), FDTYPE)
        d2    = tf.cast(tf.math.abs(s2 - t22), FDTYPE)
        ok1   = tf.math.is_finite(tf.math.real(s1)) & tf.math.is_finite(tf.math.imag(s1))
        ok2   = tf.math.is_finite(tf.math.real(s2)) & tf.math.is_finite(tf.math.imag(s2))
        best  = tf.where(d1 <= d2, s1, s2)
        return tf.where(ok1 & ok2, best,
                        tf.where(ok1, s1, tf.where(ok2, s2, tr * _HALF_C)))

    return tf.cond(near_sing, _singular, _nonsingular)


def _wilkinson_shifts_pair(H, T, hi):
    hi  = tf.cast(hi, tf.int32)
    a11 = _gentry(H, hi-2, hi-2);  a12 = _gentry(H, hi-2, hi-1)
    a21 = _gentry(H, hi-1, hi-2);  a22 = _gentry(H, hi-1, hi-1)
    b11 = _gentry(T, hi-2, hi-2);  b12 = _gentry(T, hi-2, hi-1)
    b22 = _gentry(T, hi-1, hi-1)
    T_sc = tf.maximum(
        tf.maximum(tf.cast(tf.math.abs(b11), FDTYPE),
                   tf.cast(tf.math.abs(b22), FDTYPE)), _SFMIN)
    near_sing = tf.logical_or(
        tf.cast(tf.math.abs(b11), FDTYPE) < tf.constant(1e-15, FDTYPE) * T_sc,
        tf.cast(tf.math.abs(b22), FDTYPE) < tf.constant(1e-15, FDTYPE) * T_sc)
    fallback_mu = tf.cast(a22, CDTYPE)

    def _fallback():
        return fallback_mu, fallback_mu

    def _compute():
        _eps_c  = tf.constant(1e-300 + 0j, CDTYPE)
        b11s    = tf.where(tf.cast(tf.math.abs(b11), FDTYPE) < _SFMIN, _eps_c, b11)
        b22s    = tf.where(tf.cast(tf.math.abs(b22), FDTYPE) < _SFMIN, _eps_c, b22)
        t11     = a11 / b11s
        t12     = (a12 - b12 * a22 / b22s) / b11s
        t22     = a22 / b22s
        tr      = t11 + t22
        disc    = (t11 - t22) ** 2 + _FOUR_C * t12 * a21
        sq      = tf.math.sqrt(disc)
        s1      = (tr + sq) * _HALF_C;  s2 = (tr - sq) * _HALF_C
        d1      = tf.cast(tf.math.abs(s1 - t22), FDTYPE)
        d2      = tf.cast(tf.math.abs(s2 - t22), FDTYPE)
        ok1     = tf.math.is_finite(tf.math.real(s1)) & tf.math.is_finite(tf.math.imag(s1))
        ok2     = tf.math.is_finite(tf.math.real(s2)) & tf.math.is_finite(tf.math.imag(s2))
        fb      = tr * _HALF_C
        closer  = tf.where(d1 <= d2, s1, s2)
        farther = tf.where(d1 <= d2, s2, s1)
        mu1     = tf.where(ok1 & ok2, closer,  tf.where(ok1, s1, fb))
        mu2     = tf.where(ok1 & ok2, farther, tf.where(ok2, s2, fb))
        sep        = tf.cast(tf.math.abs(mu1 - mu2), FDTYPE)
        scale      = tf.cast(tf.maximum(
            tf.cast(tf.math.abs(mu1) + tf.math.abs(mu2), FDTYPE), _SFMIN), FDTYPE)
        coincident = sep < tf.constant(1e-6, FDTYPE) * scale
        delta      = tf.cast(tf.constant(1e-4, FDTYPE) * scale, CDTYPE)
        mu1 = tf.where(coincident, mu1 + delta, mu1)
        mu2 = tf.where(coincident, mu2 - delta, mu2)
        return mu1, mu2

    mu1_f, mu2_f = _fallback()
    mu1_c, mu2_c = _compute()
    mu1 = tf.cond(near_sing, lambda: mu1_f, lambda: mu1_c)
    mu2 = tf.cond(near_sing, lambda: mu2_f, lambda: mu2_c)
    return mu1, mu2


# ══════════════════════════════════════════════════════════════════════════════
# §11  K-blocked Q/Z update helper  (FIX-25, patched FIX-29b)
# ══════════════════════════════════════════════════════════════════════════════

def _apply_block_rotations(Q, Z, c_L, s_L, c_R, s_R, lo, hi, n_s):
    K = K_BLOCK
    lo_i = tf.cast(lo, tf.int32)
    hi_i = tf.cast(hi, tf.int32)
    n_blocks = n_s // K + 1

    slab_size: int = min(K + 1, n_s)
    n_rots:    int = min(K, slab_size - 1)

    for blk in range(n_blocks):
        b_start   = lo_i + blk * K
        b_end     = tf.minimum(b_start + K, hi_i)
        block_len = b_end - b_start
        do_block  = block_len > 0

        def _process_block(Q=Q, Z=Z, b_start=b_start, b_end=b_end,
                           block_len=block_len):
            U_Q = tf.eye(slab_size, dtype=CDTYPE)
            U_Z = tf.eye(slab_size, dtype=CDTYPE)
            for k in range(n_rots):
                global_j = b_start + k
                in_range = global_j < hi_i
                c_Lk = tf.where(in_range, tf.cast(c_L[global_j], FDTYPE), _ONE_F)
                s_Lk = tf.where(in_range, s_L[global_j], _ZERO_C)
                c_Rk = tf.where(in_range, tf.cast(c_R[global_j], FDTYPE), _ONE_F)
                s_Rk = tf.where(in_range, s_R[global_j], _ZERO_C)
                U_Q  = _rot_R_small(U_Q, c_Lk, -s_Lk, k, k + 1)
                U_Z  = _rot_R_small(U_Z, c_Rk,  s_Rk, k, k + 1)
            Q_slab = tf.slice(tf.transpose(Q), [b_start, 0], [slab_size, n_s])
            Z_slab = tf.slice(tf.transpose(Z), [b_start, 0], [slab_size, n_s])
            new_Q_slab = tf.linalg.adjoint(U_Q) @ Q_slab
            new_Z_slab = tf.linalg.adjoint(U_Z) @ Z_slab
            row_ids = tf.cast(tf.range(slab_size), tf.int32) + b_start
            Q_T = tf.tensor_scatter_nd_update(
                tf.transpose(Q), row_ids[:, tf.newaxis], new_Q_slab)
            Z_T = tf.tensor_scatter_nd_update(
                tf.transpose(Z), row_ids[:, tf.newaxis], new_Z_slab)
            return tf.transpose(Q_T), tf.transpose(Z_T)

        Q, Z = tf.cond(do_block, _process_block, lambda: (Q, Z))

    return Q, Z


# ══════════════════════════════════════════════════════════════════════════════
# §11b  Aggressive Early Deflation  (FIX-26, FIX-33: corrected window formula)
# ══════════════════════════════════════════════════════════════════════════════

def _aed_auto_window(n_s: int) -> int:
    """
    AED window size.

        n <  8 : 0             (AED disabled)
        n < 16 : max(2, n//2)
        n < 24 : max(8, n//2)  (FIX-31: ~50% for n in [16,24))
        n < 64 : max(8, n//4)  (FIX-30 restored for n in [24,64))
        n ≥ 64 : min(n//4, 64)
    """
    if n_s < 8:   return 0
    if n_s < 16:  return max(2, n_s // 2)
    if n_s < 24:  return max(8, n_s // 2)
    if n_s < 64:  return max(8, n_s // 4)
    return min(n_s // 4, 64)


def _aed_attempt(H, T, Q, Z, lo, hi, aw, window_qz_fn, n_s, tol_aed):
    k_top       = hi - tf.constant(aw, tf.int32)
    enough_room = k_top >= lo

    def _do_aed():
        k_top_i = tf.cast(k_top, tf.int32)
        H_w = tf.slice(H, tf.stack([k_top_i, k_top_i]), tf.constant([aw, aw]))
        T_w = tf.slice(T, tf.stack([k_top_i, k_top_i]), tf.constant([aw, aw]))
        AA_w, BB_w, Q_w, Z_w, _, _, _, _ = window_qz_fn(H_w, T_w)
        k_top_safe = tf.maximum(k_top_i, tf.constant(1, tf.int32))
        spike_abs  = tf.where(
            k_top_i > lo,
            tf.cast(tf.math.abs(tf.gather_nd(
                H, tf.stack([k_top_safe, k_top_safe - 1]))), FDTYPE),
            _ZERO_F)
        q0_abs   = tf.cast(tf.math.abs(Q_w[0, :]), FDTYPE)
        aa_diag  = tf.cast(tf.math.abs(tf.linalg.diag_part(AA_w)), FDTYPE)
        bb_diag  = tf.cast(tf.math.abs(tf.linalg.diag_part(BB_w)), FDTYPE)
        scale    = tf.maximum(aa_diag + bb_diag, _SFMIN)
        coupling = spike_abs * q0_abs
        tol_f    = tf.constant(tol_aed, FDTYPE)
        deflated = coupling <= tol_f * scale
        n_def    = tf.reduce_sum(tf.cast(deflated, tf.int32))
        n_shifts = tf.constant(aw, tf.int32) - n_def

        AA_r, BB_r, Q_r, Z_r, _ = _ztgsen_wl(
            AA_w, BB_w, Q_w, Z_w,
            lambda alpha, beta: tf.logical_not(deflated))

        row_ids     = tf.cast(tf.range(aw), tf.int32) + k_top_i
        col_ids     = row_ids
        Q_r_H       = tf.linalg.adjoint(Q_r)
        H_win_rows  = tf.gather(H, row_ids)
        T_win_rows  = tf.gather(T, row_ids)
        H1 = tf.tensor_scatter_nd_update(H, row_ids[:, tf.newaxis], Q_r_H @ H_win_rows)
        T1 = tf.tensor_scatter_nd_update(T, row_ids[:, tf.newaxis], Q_r_H @ T_win_rows)

        all_rows = tf.cast(tf.tile(tf.range(n_s)[:, tf.newaxis], [1, aw]), tf.int32)
        all_cols = tf.tile(col_ids[tf.newaxis, :], [n_s, 1])
        idx_col  = tf.stack([tf.reshape(all_rows, [-1]),
                             tf.reshape(all_cols, [-1])], axis=1)

        H_win_cols = tf.gather(H1, col_ids, axis=1)
        T_win_cols = tf.gather(T1, col_ids, axis=1)
        H2 = tf.tensor_scatter_nd_update(H1, idx_col, tf.reshape(H_win_cols @ Z_r, [-1]))
        T2 = tf.tensor_scatter_nd_update(T1, idx_col, tf.reshape(T_win_cols @ Z_r, [-1]))

        Q_win = tf.gather(Q, col_ids, axis=1)
        Z_win = tf.gather(Z, col_ids, axis=1)
        Q2 = tf.tensor_scatter_nd_update(Q, idx_col, tf.reshape(Q_win @ Q_r, [-1]))
        Z2 = tf.tensor_scatter_nd_update(Z, idx_col, tf.reshape(Z_win @ Z_r, [-1]))

        def _zero_coupling():
            # Zero the DEFLATED spike rows (j >= n_shifts).
            i_range    = tf.cast(tf.range(aw), tf.int32)
            is_def_pos = i_range >= n_shifts
            c_row_ids  = i_range + k_top_i
            c_col_id   = k_top_i - 1
            cur_vals   = tf.gather_nd(
                H2, tf.stack([c_row_ids, tf.fill([aw], c_col_id)], axis=1))
            new_vals = tf.where(is_def_pos, tf.zeros([aw], CDTYPE), cur_vals)
            fix_idx  = tf.stack([c_row_ids, tf.fill([aw], c_col_id)], axis=1)
            return tf.tensor_scatter_nd_update(H2, fix_idx, new_vals)

        H3 = tf.cond(k_top_i > lo, _zero_coupling, lambda: H2)
        return H3, T2, Q2, Z2, hi - n_def, n_def > 0

    def _skip():
        return H, T, Q, Z, hi, tf.constant(False)

    return tf.cond(enough_room, _do_aed, _skip)


# ══════════════════════════════════════════════════════════════════════════════
# §11c  Householder Reflector Primitives  (FIX-27)
# ══════════════════════════════════════════════════════════════════════════════

def _householder_vec(v: tf.Tensor):
    v  = tf.cast(v, CDTYPE)
    KK = int(v.shape[0])

    v0     = v[0]
    nrm_v  = tf.cast(_real_norm(v), FDTYPE)
    abs_v0 = tf.cast(tf.math.abs(v0), FDTYPE)
    phase  = tf.where(abs_v0 > _SFMIN,
                      v0 / tf.cast(tf.maximum(abs_v0, _SFMIN), CDTYPE),
                      tf.cast(1.0, CDTYPE))
    alpha  = -phase * tf.cast(tf.maximum(nrm_v, _SFMIN), CDTYPE)
    e1     = tf.one_hot(0, KK, dtype=CDTYPE)
    u      = v - alpha * e1

    u_norm_sq = tf.cast(
        tf.math.real(tf.reduce_sum(tf.math.conj(u) * u)), FDTYPE)
    tau = tf.cast(
        tf.where(u_norm_sq > _SFMIN,
                 tf.constant(2.0, FDTYPE) / u_norm_sq,
                 _ZERO_F),
        CDTYPE)
    trivial = nrm_v < _SFMIN
    tau     = tf.where(trivial, _ZERO_C, tau)
    return u, tau


def _scatter_cols(M_full: tf.Tensor,
                  block:   tf.Tensor,
                  col_start: tf.Tensor,
                  n_s:     int,
                  num_cols: int) -> tf.Tensor:
    col_ids = tf.cast(tf.range(num_cols), tf.int32) + tf.cast(col_start, tf.int32)
    rows    = tf.cast(tf.tile(tf.range(n_s)[:, tf.newaxis], [1, num_cols]), tf.int32)
    cols    = tf.tile(col_ids[tf.newaxis, :], [n_s, 1])
    idx     = tf.stack([tf.reshape(rows, [-1]), tf.reshape(cols, [-1])], axis=1)
    return tf.tensor_scatter_nd_update(M_full, idx, tf.reshape(block, [-1]))


def _apply_hh_left(M, u, tau, j_start, KK, n_s):
    j_i   = tf.cast(j_start, tf.int32)
    block = tf.slice(M, [j_i, 0], [KK, n_s])
    w     = tf.einsum('i,ij->j', tf.math.conj(u), block)
    new_block = block - tau * u[:, tf.newaxis] * w[tf.newaxis, :]
    row_ids   = tf.cast(tf.range(KK), tf.int32) + j_i
    return tf.tensor_scatter_nd_update(M, row_ids[:, tf.newaxis], new_block)


def _apply_hh_right(M, u, tau, j_start, KK, n_s):
    j_i       = tf.cast(j_start, tf.int32)
    block     = tf.slice(M, [0, j_i], [n_s, KK])
    w         = tau * tf.linalg.matvec(block, u)
    new_block = block - w[:, tf.newaxis] * tf.math.conj(u)[tf.newaxis, :]
    return _scatter_cols(M, new_block, j_i, n_s, KK)


# ══════════════════════════════════════════════════════════════════════════════
# §11d  Multi-Shift Francis QZ — shift utilities  (FIX-27, patched FIX-29b/c)
# ══════════════════════════════════════════════════════════════════════════════

def _auto_n_shifts(n_s: int) -> int:
    """
    Number of Francis QZ shifts for the outer iteration loop.

    FIX-37: restored to FIX-33 values (FIX-36's K=6 for n≥32 reverted).
    K=6 combined with the FIX-36 aed_freq=2 change caused n=32 tf_min to
    jump from 48 ms to 3913 ms even for easy seeds.  With the root cause
    (aed_freq=2) now fully reverted, K=6 may be safe, but its benefit is
    unproven and its risk is non-trivial; it is deferred to a future fix.

        n <  8 : K=1
        n < 16 : K=2
        n ≥ 16 : K=4
    """
    if n_s < 8:  return 1
    if n_s < 16: return 2
    return 4


def _compute_k_shifts(H, T, hi, K):
    shifts = []
    for i in range(K // 2):
        hi_i = tf.maximum(tf.cast(hi, tf.int32) - tf.constant(2 * i, tf.int32),
                          tf.constant(2, tf.int32))
        mu1, mu2 = _wilkinson_shifts_pair(H, T, hi_i)
        shifts.extend([mu1, mu2])
    if K % 2 == 1:
        hi_1 = tf.maximum(tf.cast(hi, tf.int32), tf.constant(1, tf.int32))
        shifts.append(_wilkinson_shift(H, T, hi_1))
    return tf.stack(shifts)


def _multi_shift_initial_vector(H, T, lo, shifts, K):
    KK    = K + 1
    lo_i  = tf.cast(lo, tf.int32)
    H_blk = tf.slice(H, [lo_i, lo_i], [KK, KK])
    T_blk = tf.slice(T, [lo_i, lo_i], [KK, KK])
    v     = tf.one_hot(0, KK, dtype=CDTYPE)
    for i in range(K):
        mu = tf.cast(shifts[i], CDTYPE)
        v = tf.linalg.matvec(H_blk - mu * T_blk, v)
    return v


# ══════════════════════════════════════════════════════════════════════════════
# §11e  WY Panel-Blocking Primitives  (FIX-28, patched FIX-29c)
# ══════════════════════════════════════════════════════════════════════════════

def _auto_wy_panel(n_s: int) -> int:
    if n_s < 16: return 1
    if n_s < 64: return 4
    return 8


def _wy_accum_right(V, u, tau, k, M, KK):
    V_block  = tf.slice(V, [0, k], [M, KK])
    w        = tf.linalg.matvec(V_block, u)
    new_blk  = V_block - tau * w[:, tf.newaxis] * tf.math.conj(u)[tf.newaxis, :]
    col_ids  = tf.cast(tf.range(KK), tf.int32) + k
    all_rows = tf.cast(tf.tile(tf.range(M)[:, tf.newaxis], [1, KK]), tf.int32)
    all_cols = tf.tile(col_ids[tf.newaxis, :], [M, 1])
    idx      = tf.stack([tf.reshape(all_rows, [-1]),
                          tf.reshape(all_cols, [-1])], axis=1)
    return tf.tensor_scatter_nd_update(V, idx, tf.reshape(new_blk, [-1]))


def _apply_wy_panel(QZ, V, j_panel, n_s, M):
    j_i   = tf.cast(j_panel, tf.int32)
    block = tf.slice(QZ, [0, j_i], [n_s, M])
    new_block = block @ V
    return _scatter_cols(QZ, new_block, j_i, n_s, M)


# ══════════════════════════════════════════════════════════════════════════════
# §11g  Band-Restricted H/T Update Primitives  (FIX-29, patched FIX-30)
# ══════════════════════════════════════════════════════════════════════════════

def _auto_band_restrict(n_s: int) -> bool:
    return n_s >= 16


def _apply_hh_left_band(M, u, tau, j_row, j_col_start, KK, n_s):
    """Band-restricted LEFT Householder (FIX-30: XLA-compatible)."""
    j_row_i = tf.cast(j_row,       tf.int32)
    j_col_i = tf.cast(j_col_start, tf.int32)
    block     = tf.slice(M, [j_row_i, 0], [KK, n_s])
    w         = tf.einsum('i,ij->j', tf.math.conj(u), block)
    new_block = block - tau * u[:, tf.newaxis] * w[tf.newaxis, :]
    col_mask    = tf.range(n_s, dtype=tf.int32) >= j_col_i
    final_block = tf.where(col_mask[tf.newaxis, :], new_block, block)
    row_ids = tf.cast(tf.range(KK), tf.int32) + j_row_i
    return tf.tensor_scatter_nd_update(M, row_ids[:, tf.newaxis], final_block)


def _apply_hh_right_band(M, u, tau, j_col, j_row_end, KK, n_s):
    """Band-restricted RIGHT Householder (FIX-30: XLA-compatible; FIX-29c)."""
    j_col_i     = tf.cast(j_col,    tf.int32)
    j_row_end_i = tf.minimum(tf.cast(j_row_end, tf.int32),
                              tf.constant(n_s, tf.int32))
    block     = tf.slice(M, [0, j_col_i], [n_s, KK])
    w         = tau * tf.linalg.matvec(block, u)
    new_block = block - w[:, tf.newaxis] * tf.math.conj(u)[tf.newaxis, :]
    row_mask    = tf.range(n_s, dtype=tf.int32) < j_row_end_i
    final_block = tf.where(row_mask[:, tf.newaxis], new_block, block)
    return _scatter_cols(M, final_block, j_col_i, n_s, KK)


# ══════════════════════════════════════════════════════════════════════════════
# §11f  Multi-Shift Francis QZ Step with WY Panels + Band Restriction (FIX-29)
# ══════════════════════════════════════════════════════════════════════════════

def _multi_shift_qz_step_wy(H, T, Q, Z, lo, hi, K, n_s, shifts,
                              nb=None, band_restrict=True):
    if nb is None:
        nb = _auto_wy_panel(n_s)

    KK   = K + 1
    M    = KK + nb
    lo_i = tf.cast(lo, tf.int32)
    hi_i = tf.cast(hi, tf.int32)
    KK_t = tf.constant(KK, tf.int32)
    j_max = tf.constant(n_s - KK, tf.int32)

    p         = _multi_shift_initial_vector(H, T, lo, shifts, K)
    u_L0, tau_L0 = _householder_vec(p)

    if band_restrict:
        j_col_H_init  = tf.maximum(tf.constant(0, tf.int32), lo_i - 1)
        j_col_T_init  = lo_i
        H = _apply_hh_left_band(H, u_L0, tau_L0, lo_i, j_col_H_init, KK, n_s)
        T = _apply_hh_left_band(T, u_L0, tau_L0, lo_i, j_col_T_init, KK, n_s)
    else:
        H = _apply_hh_left(H, u_L0, tau_L0, lo_i, KK, n_s)
        T = _apply_hh_left(T, u_L0, tau_L0, lo_i, KK, n_s)
    Q = _apply_hh_right(Q, u_L0, tau_L0, lo_i, KK, n_s)

    t_col0       = tf.squeeze(tf.slice(T, [lo_i, lo_i], [KK, 1]), axis=1)
    u_R0, tau_R0 = _householder_vec(t_col0)

    if band_restrict:
        j_rend_H_init = tf.minimum(lo_i + tf.constant(KK + 1, tf.int32),
                                    tf.constant(n_s, tf.int32))
        j_rend_T_init = tf.minimum(lo_i + tf.constant(KK, tf.int32),
                                    tf.constant(n_s, tf.int32))
        H = _apply_hh_right_band(H, u_R0, tau_R0, lo_i, j_rend_H_init, KK, n_s)
        T = _apply_hh_right_band(T, u_R0, tau_R0, lo_i, j_rend_T_init, KK, n_s)
    else:
        H = _apply_hh_right(H, u_R0, tau_R0, lo_i, KK, n_s)
        T = _apply_hh_right(T, u_R0, tau_R0, lo_i, KK, n_s)
    Z = _apply_hh_right(Z, u_R0, tau_R0, lo_i, KK, n_s)

    def _panel_cond(j_panel, H, T, Q, Z):
        return j_panel <= hi_i - KK_t

    def _panel_body(j_panel, H, T, Q, Z):
        V_L = tf.eye(M, dtype=CDTYPE)
        V_R = tf.eye(M, dtype=CDTYPE)

        for k in range(nb):
            j_dyn    = j_panel + tf.constant(k, tf.int32)
            j_safe   = tf.minimum(j_dyn, j_max)
            in_range = tf.cast(j_dyn <= hi_i - KK_t, tf.bool)

            col_L = tf.squeeze(
                tf.slice(H, tf.stack([j_safe, j_safe]), [KK, 1]), axis=1)
            u_L, tau_L_raw = _householder_vec(col_L)
            tau_L = tf.where(in_range, tau_L_raw, _ZERO_C)

            if band_restrict:
                j_col_H = tf.maximum(tf.constant(0, tf.int32), j_safe - 1)
                j_col_T = j_safe
                H = _apply_hh_left_band(H, u_L, tau_L, j_safe, j_col_H, KK, n_s)
                T = _apply_hh_left_band(T, u_L, tau_L, j_safe, j_col_T, KK, n_s)
            else:
                H = _apply_hh_left(H, u_L, tau_L, j_safe, KK, n_s)
                T = _apply_hh_left(T, u_L, tau_L, j_safe, KK, n_s)

            V_L = _wy_accum_right(V_L, u_L, tau_L, k, M, KK)

            col_R = tf.squeeze(
                tf.slice(T, tf.stack([j_safe, j_safe]), [KK, 1]), axis=1)
            u_R, tau_R_raw = _householder_vec(col_R)
            tau_R = tf.where(in_range, tau_R_raw, _ZERO_C)

            if band_restrict:
                j_rend_H = tf.minimum(j_safe + tf.constant(KK + 1, tf.int32),
                                       tf.constant(n_s, tf.int32))
                j_rend_T = tf.minimum(j_safe + tf.constant(KK, tf.int32),
                                       tf.constant(n_s, tf.int32))
                H = _apply_hh_right_band(H, u_R, tau_R, j_safe, j_rend_H, KK, n_s)
                T = _apply_hh_right_band(T, u_R, tau_R, j_safe, j_rend_T, KK, n_s)
            else:
                H = _apply_hh_right(H, u_R, tau_R, j_safe, KK, n_s)
                T = _apply_hh_right(T, u_R, tau_R, j_safe, KK, n_s)

            V_R = _wy_accum_right(V_R, u_R, tau_R, k, M, KK)

        Q = _apply_wy_panel(Q, V_L, j_panel, n_s, M)
        Z = _apply_wy_panel(Z, V_R, j_panel, n_s, M)

        return j_panel + tf.constant(nb, tf.int32), H, T, Q, Z

    _, H, T, Q, Z = tf.while_loop(
        _panel_cond,
        _panel_body,
        [lo_i + 1, H, T, Q, Z],
        shape_invariants=[
            tf.TensorSpec([],         tf.int32),
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([n_s, n_s], CDTYPE),
        ],
        maximum_iterations=n_s)

    return H, T, Q, Z


# ══════════════════════════════════════════════════════════════════════════════
# §12  Single QZ Step — Givens / K-blocked  (FIX-25 fallback)
# ══════════════════════════════════════════════════════════════════════════════

def _qz_step(H, T, Q, Z, lo, hi, exc_shift, use_exc):
    """Single-shift Francis QZ step with K-blocked Q/Z update."""
    lo  = tf.cast(lo, tf.int32);  hi = tf.cast(hi, tf.int32)
    n_m = tf.shape(H)[0]
    n_s = int(H.shape[0])

    mu_w = _wilkinson_shift(H, T, hi)
    mu   = tf.where(use_exc, tf.cast(exc_shift, CDTYPE), mu_w)
    f = _gentry(H, lo, lo) - mu * _gentry(T, lo, lo)
    g = _gentry(H, lo + 1, lo)

    c_L_buf = tf.zeros([n_s], FDTYPE)
    s_L_buf = tf.zeros([n_s], CDTYPE)
    c_R_buf = tf.zeros([n_s], FDTYPE)
    s_R_buf = tf.zeros([n_s], CDTYPE)

    def _cond(j, H, T, c_L_buf, s_L_buf, c_R_buf, s_R_buf, f, g):
        return j < hi - 1

    def _body(j, H, T, c_L_buf, s_L_buf, c_R_buf, s_R_buf, f, g):
        c_L, s_L = _cs(f, g)
        H = _rot_L(H, c_L,  s_L, j, j + 1)
        T = _rot_L(T, c_L,  s_L, j, j + 1)
        j1      = tf.reshape(tf.cast(j, tf.int32), [1, 1])
        c_L_buf = tf.tensor_scatter_nd_update(
            c_L_buf, j1, tf.reshape(tf.cast(c_L, FDTYPE), [1]))
        s_L_buf = tf.tensor_scatter_nd_update(
            s_L_buf, j1, tf.reshape(tf.cast(s_L, CDTYPE), [1]))
        c_R, s_R = _cs(_gentry(T, j+1, j+1), _gentry(T, j+1, j))
        H = _rot_R(H, c_R, s_R, j, j + 1)
        T = _rot_R(T, c_R, s_R, j, j + 1)
        c_R_buf = tf.tensor_scatter_nd_update(
            c_R_buf, j1, tf.reshape(tf.cast(c_R, FDTYPE), [1]))
        s_R_buf = tf.tensor_scatter_nd_update(
            s_R_buf, j1, tf.reshape(tf.cast(s_R, CDTYPE), [1]))
        j2s   = tf.minimum(j + 2, n_m - 1)
        new_f = _gentry(H, j + 1, j)
        new_g = tf.where(j + 2 < hi, _gentry(H, j2s, j), _ZERO_C)
        return j + 1, H, T, c_L_buf, s_L_buf, c_R_buf, s_R_buf, new_f, new_g

    _, H, T, c_L_buf, s_L_buf, c_R_buf, s_R_buf, _, _ = tf.while_loop(
        _cond, _body,
        [lo, H, T, c_L_buf, s_L_buf, c_R_buf, s_R_buf, f, g],
        maximum_iterations=tf.cast(hi - lo, tf.int32))

    Q, Z = _apply_block_rotations(
        Q, Z, c_L_buf, s_L_buf, c_R_buf, s_R_buf, lo, hi, n_s)
    return H, T, Q, Z


# ══════════════════════════════════════════════════════════════════════════════
# §13  QZ Iterations  (FIX-37: fully restored to FIX-33 baseline)
# ══════════════════════════════════════════════════════════════════════════════

def _qz_iters(H_in, T_in, Q_in, Z_in,
              max_sweeps:    int   = 1000,
              tol:           float = 1e-13,
              reortho_freq:  int   = 0,
              aed_window:    int   = -1,
              aed_freq:      int   = 1,
              n_shifts:      int   = -1,
              wy_panel:      int   = -1,
              band_restrict: int   = -1):
    """
    QZ iteration loop.

    aed_freq : int, default 1
        Call AED every aed_freq outer iterations.  Values < 1 are clamped to 1.
        FIX-37: FIX-36's auto-aed_freq logic (max(1, aw//4)) is fully reverted.
        For n=16 (aw=8) and n=20 (aw=10), AED is the primary convergence
        mechanism (window covers ≥50% of the active subproblem).  Halving
        aed_freq from 1 to 2 caused 100× and 300× regressions respectively.
        Always 1 is correct and safe for all tested sizes.

    exc_period : max(2*n, 4)
        FIX-37: restored from FIX-36's max(n, 4).  More-frequent exceptional
        shifts did not help performance and interacted negatively with the
        halved AED frequency in FIX-36.
    """
    H = tf.cast(H_in, CDTYPE);  T = tf.cast(T_in, CDTYPE)
    Q = tf.cast(Q_in, CDTYPE);  Z = tf.cast(Z_in, CDTYPE)
    n   = tf.shape(H)[0]
    n_s = int(H_in.shape[0])

    K  = _auto_n_shifts(n_s)  if n_shifts  < 0 else max(1, min(int(n_shifts), n_s - 1))
    nb = _auto_wy_panel(n_s)  if wy_panel  < 0 else max(1, int(wy_panel))

    if band_restrict < 0:
        use_band = _auto_band_restrict(n_s)
    else:
        use_band = bool(band_restrict)

    if aed_window < 0:
        aw = _aed_auto_window(n_s)
    else:
        aw = min(int(aed_window), n_s)

    use_aed = (aw >= 2)

    if use_aed:
        window_qz_fn = _get_qz_core_fn(
            aw, balance=True, normalize=True, tol=tol,
            max_sweeps=100, reortho_freq=0,
            jit_compile=True, aed_window=0, aed_freq=1,
            n_shifts=-1, wy_panel=1, band_restrict=0)

        # FIX-37: aed_freq is always treated as a literal integer ≥ 1.
        # The FIX-36 auto-aed_freq formula (max(1, aw//4)) is not used.
        _aed_freq_eff = max(1, int(aed_freq))
        aed_freq_t    = tf.constant(_aed_freq_eff, tf.int32)

    tol_f   = tf.constant(tol, FDTYPE)
    H_scale = tf.cast(tf.reduce_max(tf.math.abs(H)), FDTYPE)
    T_scale = tf.cast(tf.reduce_max(tf.math.abs(T)), FDTYPE)
    g_floor = tf.maximum(tol_f * tf.maximum(H_scale, T_scale), _SFMIN)

    max_iter = tf.cast(max_sweeps, tf.int32) * n
    hi0      = tf.cast(n, tf.int32)

    # FIX-37: exc_period = max(2*n, 4) — restored from FIX-36's max(n, 4).
    exc_period       = tf.maximum(2 * n, tf.constant(4, tf.int32))
    reortho_int      = tf.constant(reortho_freq, tf.int32)
    safe_reortho_int = tf.maximum(reortho_int, tf.constant(1, tf.int32))
    K_plus_one_t     = tf.constant(K + 1, tf.int32)

    def _thresh(M, r, d1, d2):
        h11 = tf.cast(tf.math.abs(_gentry(M, d1, d1)), FDTYPE)
        h22 = tf.cast(tf.math.abs(_gentry(M, d2, d2)), FDTYPE)
        return tf.maximum(tol_f * (h11 + h22), g_floor)

    def _def_cond(H, hi):
        hi_s = tf.maximum(hi, 2)
        return tf.logical_and(
            hi > 1,
            tf.cast(tf.math.abs(_gentry(H, hi_s-1, hi_s-2)), FDTYPE)
                <= _thresh(H, hi_s-1, hi_s-2, hi_s-1))

    def _def_body(H, hi):
        return _sentry(H, hi-1, hi-2, _ZERO_C), hi - 1

    def _lo_cond(H, lo):
        lo_s = tf.maximum(lo, 1)
        return tf.logical_and(
            lo > 0,
            tf.cast(tf.math.abs(_gentry(H, lo_s, lo_s-1)), FDTYPE)
                > _thresh(H, lo_s, lo_s-1, lo_s))

    def _lo_body(H, lo):
        return H, lo - 1

    def _outer_cond(H, T, Q, Z, hi, icount, stag, prev_hi):
        return tf.logical_and(hi > 1, icount < max_iter)

    def _outer_body(H, T, Q, Z, hi, icount, stag, prev_hi):
        H, hi = tf.while_loop(
            _def_cond, _def_body, [H, hi],
            maximum_iterations=tf.cast(n, tf.int32))
        H, lo = tf.while_loop(
            _lo_cond, _lo_body, [H, hi - 1],
            maximum_iterations=tf.cast(n, tf.int32))
        H = tf.cond(lo > 0,
                    lambda: _sentry(H, lo, lo-1, _ZERO_C),
                    lambda: H)

        new_stag = tf.where(hi < prev_hi, tf.constant(0, tf.int32), stag + 1)
        use_exc  = tf.logical_and(
            new_stag > 0,
            tf.math.equal(tf.math.floormod(new_stag, exc_period), 0))

        hi_s    = tf.maximum(hi, 2)
        exc_val = tf.cast(tf.math.abs(_gentry(H, hi_s-1, hi_s-2)), CDTYPE)

        diag_H  = tf.math.real(tf.linalg.diag_part(H))
        diag_T  = tf.math.real(tf.linalg.diag_part(T))
        has_nan = tf.logical_not(
            tf.math.reduce_all(tf.math.is_finite(diag_H)) &
            tf.math.reduce_all(tf.math.is_finite(diag_T)))
        H       = tf.cond(has_nan,
                          lambda: _sentry(H, hi_s-1, hi_s-2, _ZERO_C),
                          lambda: H)
        use_exc = tf.logical_or(use_exc, has_nan)
        exc_val = tf.where(has_nan, tf.cast(1.0 + 0j, CDTYPE), exc_val)

        def _do_single():
            return _qz_step(H, T, Q, Z, lo, hi, exc_val, use_exc)

        if K >= 2:
            def _do_multi():
                shifts = _compute_k_shifts(H, T, hi, K)
                return _multi_shift_qz_step_wy(
                    H, T, Q, Z, lo, hi, K, n_s, shifts,
                    nb=nb, band_restrict=use_band)

            can_multi = tf.logical_and(
                hi - lo >= K_plus_one_t,
                tf.logical_not(use_exc))

            def _do_step():
                return tf.cond(can_multi, _do_multi, _do_single)
        else:
            def _do_step():
                return _do_single()

        H, T, Q, Z = tf.cond(hi > 1, _do_step, lambda: (H, T, Q, Z))

        # ── AED: call every aed_freq_eff iterations ───────────────────────
        if use_aed:
            do_aed = tf.math.equal(
                tf.math.floormod(icount + 1, aed_freq_t), 0)

            def _try_aed():
                return _aed_attempt(
                    H, T, Q, Z, lo, hi, aw, window_qz_fn, n_s, tol)

            H, T, Q, Z, hi, _ = tf.cond(
                do_aed,
                _try_aed,
                lambda: (H, T, Q, Z, hi, tf.constant(False)))

        do_reortho = tf.logical_and(
            reortho_int > 0,
            tf.math.equal(
                tf.math.floormod(icount + 1, safe_reortho_int), 0))
        Q, Z = tf.cond(
            do_reortho,
            lambda: _reorthogonalize(Q, Z),
            lambda: (Q, Z))

        return H, T, Q, Z, hi, icount + 1, new_stag, hi

    H, T, Q, Z, hi_fin, icount_fin, _, _ = tf.while_loop(
        _outer_cond, _outer_body,
        [H, T, Q, Z,
         hi0,
         tf.constant(0, tf.int32),
         tf.constant(0, tf.int32),
         hi0],
        shape_invariants=[
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([], tf.int32),
            tf.TensorSpec([], tf.int32),
            tf.TensorSpec([], tf.int32),
            tf.TensorSpec([], tf.int32)],
        maximum_iterations=max_iter)

    _sqrt_eps   = float(max(tol, 1.5e-8))
    tol_f_cln   = tf.constant(_sqrt_eps, FDTYPE)
    H_diag_cln  = tf.cast(tf.reduce_max(tf.math.abs(tf.linalg.diag_part(H))), FDTYPE)
    T_diag_cln  = tf.cast(tf.reduce_max(tf.math.abs(tf.linalg.diag_part(T))), FDTYPE)
    g_floor_cln = tf.maximum(
        tol_f_cln * tf.maximum(H_diag_cln, T_diag_cln), _SFMIN)
    diag_abs     = tf.cast(tf.math.abs(tf.linalg.diag_part(H)), FDTYPE)
    thresh_vec   = tf.maximum(
        tol_f_cln * (diag_abs[:-1] + diag_abs[1:]), g_floor_cln)
    sub_diag     = tf.linalg.diag_part(H, k=-1)
    sub_diag_abs = tf.cast(tf.math.abs(sub_diag), FDTYPE)
    new_sub_diag = tf.where(
        sub_diag_abs <= thresh_vec, tf.zeros_like(sub_diag), sub_diag)
    H = tf.linalg.set_diag(H, new_sub_diag, k=-1)

    converged = hi_fin <= 1
    return H, T, Q, Z, converged, icount_fin


# ══════════════════════════════════════════════════════════════════════════════
# §14  Schur Form Normalisation
# ══════════════════════════════════════════════════════════════════════════════

def _normalize_schur(AA, BB, Q):
    bb_diag  = tf.linalg.diag_part(BB)
    bb_abs   = tf.cast(tf.math.abs(bb_diag), FDTYPE)
    safe_abs = tf.cast(tf.maximum(bb_abs, _SFMIN), CDTYPE)
    phase    = bb_diag / safe_abs
    phase    = tf.where(bb_abs < _SFMIN, tf.ones_like(phase), phase)
    conj_ph  = tf.math.conj(phase)
    AA = AA * conj_ph[:, tf.newaxis]
    BB = BB * conj_ph[:, tf.newaxis]
    Q  = Q  * phase[tf.newaxis, :]
    return AA, BB, Q


# ══════════════════════════════════════════════════════════════════════════════
# §15  Backward Error
# ══════════════════════════════════════════════════════════════════════════════

def _backward_error(A, B, AA, BB, Q, Z):
    Zh    = tf.linalg.adjoint(Z)
    res_A = _real_norm(A - Q @ AA @ Zh)
    res_B = _real_norm(B - Q @ BB @ Zh)
    nA    = tf.maximum(_real_norm(A), _SFMIN)
    nB    = tf.maximum(_real_norm(B), _SFMIN)
    return res_A / nA, res_B / nB


# ══════════════════════════════════════════════════════════════════════════════
# §16  Eigenvalue Reordering
# ══════════════════════════════════════════════════════════════════════════════

def _swap_adjacent_dyn(AA, BB, Q, Z, k):
    k   = tf.cast(k, tf.int32)
    a   = _gentry(AA, k,   k);    b = _gentry(AA, k,   k+1)
    c   = _gentry(AA, k+1, k+1)
    p   = _gentry(BB, k,   k);    q = _gentry(BB, k,   k+1)
    r   = _gentry(BB, k+1, k+1)
    w   = a * r - c * p
    w_f = tf.cast(tf.math.abs(w), FDTYPE)
    sc  = tf.maximum(
        tf.cast(tf.math.abs(a) + tf.math.abs(c), FDTYPE), _SFMIN)
    skip = w_f < tf.constant(1e-14, FDTYPE) * sc

    def _do_swap():
        v0 = c * q - b * r;  v1 = a * r - c * p
        c_R, s_R = _cs(v0, v1)
        AA_ = _rot_R(AA, c_R, s_R, k, k+1)
        BB_ = _rot_R(BB, c_R, s_R, k, k+1)
        Z_  = _rot_R(Z,  c_R, s_R, k, k+1)
        c_L, s_L = _cs(_gentry(AA_, k, k), _gentry(AA_, k+1, k))
        AA_  = _rot_L(AA_, c_L,  s_L,  k, k+1)
        BB_  = _rot_L(BB_, c_L,  s_L,  k, k+1)
        Q_   = _rot_R(Q,   c_L, -s_L,  k, k+1)
        c_R2, s_R2 = _cs(_gentry(BB_, k+1, k+1), _gentry(BB_, k+1, k))
        AA_  = _rot_R(AA_,  c_R2, s_R2, k, k+1)
        BB_  = _rot_R(BB_,  c_R2, s_R2, k, k+1)
        Z_   = _rot_R(Z_,   c_R2, s_R2, k, k+1)
        return AA_, BB_, Q_, Z_

    return tf.cond(skip, lambda: (AA, BB, Q, Z), _do_swap)


def _ztgsen_wl(AA, BB, Q, Z, select_fn):
    n_s   = int(AA.shape[0])
    alpha = tf.linalg.diag_part(AA)
    beta  = tf.linalg.diag_part(BB)
    raw_mask = select_fn(alpha, beta)
    mask     = tf.cast(raw_mask, tf.bool)
    n_sel    = tf.reduce_sum(tf.cast(mask, tf.int32))

    def inner_body(j, AA, BB, Q, Z, mask):
        sel_j  = mask[j];  sel_j1 = mask[j + 1]
        do_swap = tf.logical_and(tf.logical_not(sel_j), sel_j1)
        AA, BB, Q, Z = tf.cond(
            do_swap,
            lambda: _swap_adjacent_dyn(AA, BB, Q, Z, j),
            lambda: (AA, BB, Q, Z))
        mask_int = tf.cast(mask, tf.int32)
        mask_int = tf.cond(
            do_swap,
            lambda: tf.tensor_scatter_nd_update(
                mask_int, [[j], [j+1]],
                [tf.cast(sel_j1, tf.int32), tf.cast(sel_j, tf.int32)]),
            lambda: mask_int)
        return j + 1, AA, BB, Q, Z, tf.cast(mask_int, tf.bool)

    def outer_body(p, AA, BB, Q, Z, mask):
        _, AA, BB, Q, Z, mask = tf.while_loop(
            lambda j, *_: j < n_s - 1,
            inner_body,
            [tf.constant(0, tf.int32), AA, BB, Q, Z, mask],
            maximum_iterations=n_s - 1)
        return p + 1, AA, BB, Q, Z, mask

    _, AA, BB, Q, Z, _ = tf.while_loop(
        lambda p, *_: p < n_s,
        outer_body,
        [tf.constant(0, tf.int32), AA, BB, Q, Z, mask],
        maximum_iterations=n_s)
    return AA, BB, Q, Z, n_sel


# ══════════════════════════════════════════════════════════════════════════════
# §17  Core QZ pipeline
# ══════════════════════════════════════════════════════════════════════════════

def _qz_core(A, B, tol, max_sweeps, balance, normalize, reortho_freq,
             aed_window, aed_freq, n_shifts, wy_panel, band_restrict):
    A_c = tf.cast(A, CDTYPE);  B_c = tf.cast(B, CDTYPE)
    n_s = int(A_c.shape[0])

    norm_A_f = tf.cast(tf.maximum(_real_norm(A_c), _SFMIN), FDTYPE)
    norm_B_f = tf.cast(tf.maximum(_real_norm(B_c), _SFMIN), FDTYPE)
    r_f      = tf.math.sqrt(norm_B_f / norm_A_f)
    r_c      = tf.cast(r_f, CDTYPE)
    A_c      = A_c * r_c;  B_c = B_c / r_c

    ab_max_f = tf.cast(
        tf.reduce_max(tf.math.abs(A_c) + tf.math.abs(B_c)), FDTYPE)
    ab_max_f = tf.maximum(ab_max_f, _SFMIN)
    log2_ps  = tf.math.floor(
        tf.math.log(ab_max_f) / tf.math.log(tf.constant(2.0, FDTYPE)))
    log2_ps  = tf.clip_by_value(log2_ps, -500.0, 500.0)
    ps_f     = tf.math.pow(tf.constant(2.0, FDTYPE), log2_ps)
    ps_c     = tf.cast(ps_f, CDTYPE)
    A_c      = A_c / ps_c;  B_c = B_c / ps_c

    lscale_inv = tf.ones([n_s], FDTYPE)
    rscale_inv = tf.ones([n_s], FDTYPE)

    if balance:
        A_c, B_c, lscale, rscale = _ggbal(A_c, B_c)
        lscale_inv = tf.constant(1.0, FDTYPE) / lscale
        rscale_inv = tf.constant(1.0, FDTYPE) / rscale

    H, T, Qv, Zv = _hess_tri_wl(A_c, B_c)

    AA, BB, Q_out, Z_out, converged, n_iters = _qz_iters(
        H, T, Qv, Zv,
        max_sweeps=max_sweeps, tol=tol, reortho_freq=reortho_freq,
        aed_window=aed_window, aed_freq=aed_freq,
        n_shifts=n_shifts, wy_panel=wy_panel,
        band_restrict=band_restrict)

    if normalize:
        AA, BB, Q_out = _normalize_schur(AA, BB, Q_out)

    if balance:
        li = tf.cast(lscale_inv, CDTYPE)[:, tf.newaxis]
        ri = tf.cast(rscale_inv, CDTYPE)[:, tf.newaxis]
        Q_out = Q_out * li
        Z_out = Z_out * ri

    AA = AA * ps_c;  BB = BB * ps_c
    AA = AA / r_c;   BB = BB * r_c

    be_A, be_B = _backward_error(
        tf.cast(A, CDTYPE), tf.cast(B, CDTYPE), AA, BB, Q_out, Z_out)
    return AA, BB, Q_out, Z_out, converged, n_iters, be_A, be_B


# ══════════════════════════════════════════════════════════════════════════════
# §18  Compiled function cache
# ══════════════════════════════════════════════════════════════════════════════

@functools.lru_cache(maxsize=None)
def _get_qz_core_fn(n_s:           int,
                    balance:        bool,
                    normalize:      bool,
                    tol:            float,
                    max_sweeps:     int,
                    reortho_freq:   int,
                    jit_compile:    bool  = True,
                    aed_window:     int   = -1,
                    aed_freq:       int   = 1,
                    n_shifts:       int   = -1,
                    wy_panel:       int   = -1,
                    band_restrict:  int   = -1):
    n_shifts_resolved = 1 if n_shifts == 0 else n_shifts

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=(n_s, n_s), dtype=CDTYPE),
            tf.TensorSpec(shape=(n_s, n_s), dtype=CDTYPE),
        ],
        jit_compile=jit_compile,
    )
    def _fn(A, B):
        return _qz_core(
            A, B, tol, max_sweeps, balance, normalize, reortho_freq,
            aed_window, aed_freq, n_shifts_resolved, wy_panel, band_restrict)

    return _fn.get_concrete_function(
        tf.TensorSpec(shape=(n_s, n_s), dtype=CDTYPE),
        tf.TensorSpec(shape=(n_s, n_s), dtype=CDTYPE),
    )


# ══════════════════════════════════════════════════════════════════════════════
# §19  Public API
# ══════════════════════════════════════════════════════════════════════════════

def qz_decomposition(A, B,
                     tol:           float = 1e-13,
                     max_sweeps:    int   = 1000,
                     balance:       bool  = True,
                     normalize:     bool  = True,
                     reortho_freq:  int   = 0,
                     jit_compile:   bool  = True,
                     aed_window:    int   = -1,
                     aed_freq:      int   = 1,
                     n_shifts:      int   = -1,
                     wy_panel:      int   = -1,
                     band_restrict: int   = -1) -> QZResult:
    """
    Generalised Schur (QZ) Decomposition — industrial-grade TensorFlow.

    A = Q @ AA @ Z^H,  B = Q @ BB @ Z^H
    AA, BB upper-triangular; Q, Z unitary.

    Parameters
    ──────────
    aed_freq : int, default 1
        Call AED every aed_freq outer iterations.  Default 1 (every iteration)
        is required for correct behaviour at n=16 and n=20 where AED drives
        nearly all deflations.  Do not increase this without profiling.

    Returns QZResult(Q, Z, AA, BB, converged, n_iters,
                     backward_error_A, backward_error_B).
    """
    n = _validate_inputs(A, B)

    if n == 1:
        A_c = tf.cast(A, CDTYPE);  B_c = tf.cast(B, CDTYPE)
        AA  = tf.reshape(A_c[0, 0], [1, 1])
        BB  = tf.reshape(B_c[0, 0], [1, 1])
        Q_t = tf.eye(1, dtype=CDTYPE)
        Z_t = tf.eye(1, dtype=CDTYPE)
        if normalize:
            AA, BB, Q_t = _normalize_schur(AA, BB, Q_t)
        be_A, be_B = _backward_error(A_c, B_c, AA, BB, Q_t, Z_t)
        return QZResult(Q=Q_t, Z=Z_t, AA=AA, BB=BB,
                        converged=tf.constant(True),
                        n_iters=tf.constant(0, tf.int32),
                        backward_error_A=be_A, backward_error_B=be_B)

    _compiled = _get_qz_core_fn(
        int(n),
        bool(balance),
        bool(normalize),
        float(tol),
        int(max_sweeps),
        int(reortho_freq),
        bool(jit_compile),
        int(aed_window),
        int(aed_freq),
        int(n_shifts),
        int(wy_panel),
        int(band_restrict),
    )

    AA, BB, Q_out, Z_out, converged, n_iters, be_A, be_B = _compiled(
        tf.cast(A, CDTYPE), tf.cast(B, CDTYPE))

    if not converged.numpy():
        warnings.warn(
            f"QZ decomposition did not converge after {n_iters.numpy()} "
            f"iterations on a {n}×{n} matrix pair.  "
            f"Backward errors: A={float(be_A):.2e}, B={float(be_B):.2e}.  "
            "Increase max_sweeps or check matrix conditioning.",
            ConvergenceWarning, stacklevel=2)

    return QZResult(Q=Q_out, Z=Z_out, AA=AA, BB=BB,
                    converged=converged, n_iters=n_iters,
                    backward_error_A=be_A, backward_error_B=be_B)


# ══════════════════════════════════════════════════════════════════════════════
# §20  Batched API
# ══════════════════════════════════════════════════════════════════════════════

def qz_decomposition_batch(A_batch, B_batch,
                            tol:           float = 1e-13,
                            max_sweeps:    int   = 1000,
                            balance:       bool  = True,
                            normalize:     bool  = True,
                            reortho_freq:  int   = 0,
                            jit_compile:   bool  = True,
                            aed_window:    int   = -1,
                            aed_freq:      int   = 1,
                            n_shifts:      int   = -1,
                            wy_panel:      int   = -1,
                            band_restrict: int   = -1):
    """
    Batched QZ decomposition over a leading batch dimension.
    A_batch, B_batch : (batch, n, n) array-like.
    """
    A_b = tf.cast(A_batch, CDTYPE)
    B_b = tf.cast(B_batch, CDTYPE)
    if len(A_b.shape) != 3:
        raise ValueError(
            f"A_batch must be 3-D (batch,n,n), got {A_b.shape}.")
    if A_b.shape != B_b.shape:
        raise ValueError(
            f"Shape mismatch {A_b.shape} vs {B_b.shape}.")
    n_s = int(A_b.shape[-1])

    _core_fn = _get_qz_core_fn(
        n_s, bool(balance), bool(normalize), float(tol),
        int(max_sweeps), int(reortho_freq), bool(jit_compile),
        int(aed_window), int(aed_freq),
        int(n_shifts), int(wy_panel), int(band_restrict))

    def _single(args):
        A_i, B_i = args
        AA, BB, Q, Z, conv, nitr, beA, beB = _core_fn(A_i, B_i)
        alpha = tf.linalg.diag_part(AA)
        beta  = tf.linalg.diag_part(BB)
        return (AA, BB, Q, Z, alpha, beta,
                tf.cast(conv, FDTYPE), tf.cast(nitr, FDTYPE), beA, beB)

    results = tf.map_fn(
        _single, (A_b, B_b),
        fn_output_signature=(
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([n_s, n_s], CDTYPE),
            tf.TensorSpec([n_s],      CDTYPE),
            tf.TensorSpec([n_s],      CDTYPE),
            tf.TensorSpec([],         FDTYPE),
            tf.TensorSpec([],         FDTYPE),
            tf.TensorSpec([],         FDTYPE),
            tf.TensorSpec([],         FDTYPE)))

    keys = ['AA', 'BB', 'Q', 'Z', 'alpha', 'beta',
            'converged', 'n_iters', 'backward_error_A', 'backward_error_B']
    return dict(zip(keys, results))