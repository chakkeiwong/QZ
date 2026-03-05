import numpy as np
import tensorflow as tf

from qz_industrial import qz_decomposition, _ggbal, _gentry, CDTYPE, FDTYPE, _ggbal
from test_qz_industrial import unpack

def SimpleTestQZ():
    """
    Demonstration and numerical verification of qz_decomposition.

    Generates a random 6×6 complex matrix pair (A, B) and runs the QZ
    decomposition.  Verifies correctness by checking:

      1. RECONSTRUCTION:   max|A − Q @ AA @ Z^H|  should be near machine ε
                           max|B − Q @ BB @ Z^H|  should be near machine ε

      2. UNITARITY:        max|Q @ Q^H − I|        should be near machine ε
                           max|Z @ Z^H − I|        should be near machine ε

    Machine epsilon for float64 is approximately 2.2 × 10⁻¹⁶, so errors
    of order 10⁻¹³ to 10⁻¹⁵ indicate a correct and numerically stable result.

    The random matrices are generated purely in TensorFlow (no NumPy)
    using a seeded generator for reproducibility.
    """
    n = 6  # size of the test matrices

    # ── Build reproducible complex random matrices — no NumPy needed ──────────
    # tf.random.Generator.from_seed gives reproducible results across runs.
    gen = tf.random.Generator.from_seed(42)

    def rand_cx_mat():
        """Return a random n×n complex128 matrix with standard-normal entries."""
        r = gen.normal((n, n), dtype=tf.float64)  # real part
        i = gen.normal((n, n), dtype=tf.float64)  # imaginary part
        return tf.complex(r, i)  # combine → complex128

    A = rand_cx_mat()
    B = rand_cx_mat()

    # ── Run the QZ decomposition ──────────────────────────────────────────────
    Q, Z, AA, BB, *_ = unpack(qz_decomposition(A, B, balance=False))

    # ── Verify reconstruction:  A ≈ Q @ AA @ Z^H  and  B ≈ Q @ BB @ Z^H ──────
    Zh = tf.linalg.adjoint(Z)  # Z^H (conjugate-transpose of Z)
    A_rec = Q @ AA @ Zh  # reconstructed A from the decomposition
    B_rec = Q @ BB @ Zh  # reconstructed B from the decomposition

    # Max-norm error: the largest entry-wise absolute difference
    err_A = float(tf.reduce_max(tf.math.abs(A - A_rec)).numpy())
    err_B = float(tf.reduce_max(tf.math.abs(B - B_rec)).numpy())

    # ── Verify unitarity:  Q @ Q^H ≈ I  and  Z @ Z^H ≈ I ────────────────────
    I = tf.eye(n, dtype=CDTYPE)
    err_Q = float(tf.reduce_max(tf.math.abs(Q @ tf.linalg.adjoint(Q) - I)).numpy())
    err_Z = float(tf.reduce_max(tf.math.abs(Z @ tf.linalg.adjoint(Z) - I)).numpy())

    print("=" * 55)
    print("  QZ Decomposition Verification  (pure TensorFlow)")
    print("=" * 55)
    print(f"  max |A − Q·AA·Zᴴ|  = {err_A:.2e}  (want ≈ 1e-13 or better)")
    print(f"  max |B − Q·BB·Zᴴ|  = {err_B:.2e}  (want ≈ 1e-13 or better)")
    print(f"  Q unitarity error  = {err_Q:.2e}  (want ≈ 1e-15 or better)")
    print(f"  Z unitarity error  = {err_Z:.2e}  (want ≈ 1e-15 or better)")

    # ── Compute and display generalized eigenvalues ───────────────────────────
    # Eigenvalues are simply the ratios of the diagonal entries of AA and BB.
    # This works because AA and BB are both upper-triangular: their diagonals
    # decouple the generalized eigenvalue problem into n independent 1×1 problems.
    aa_diag = tf.linalg.diag_part(AA)  # diagonal of AA: shape (n,)
    bb_diag = tf.linalg.diag_part(BB)  # diagonal of BB: shape (n,)
    eigs = aa_diag / bb_diag  # λ_i = AA[i,i] / BB[i,i]

    print("\n  Generalized eigenvalues  λ = diag(AA) / diag(BB):")
    for i in range(n):
        lam = eigs[i].numpy()
        print(f"    λ_{i} = {lam.real:+.6f}  {lam.imag:+.6f}j")
    print("=" * 55)