"""
test_speed_no_compile.py
════════════════════════════════════════════════════════════════════════════════
Post-compile speed comparison  ·  TF-QZ  vs  scipy.linalg.qz  ·  n = 2 … 300
════════════════════════════════════════════════════════════════════════════════

Methodology
───────────
For every dimension n in BENCH_SIZES = [2, 3, 4, 5, 8, 10, 16, 20, 32, 50,
64, 100, 128, 150, 200, 250, 300]:

  Step 0 — JIT WARM-UP  [always excluded from timing and assertions]
      One call to qz_decomposition with a dedicated seed.
      This triggers @tf.function tracing / XLA compilation for the specific
      tensor shape (n, n).  The elapsed wall-clock is stored as compile_s and
      printed for reference, but never used in any ratio or assertion.

  Step 1 — SCIPY TIMING
      N_REPS(n) calls to scipy.linalg.qz(A, B, output="complex"), each on a
      freshly generated n×n complex128 pair.  Per-call times are recorded.

  Step 2 — TF POST-COMPILE TIMING
      N_REPS(n) calls to qz_decomposition on the SAME pairs used in Step 1
      (same seeds → identical matrices).  The @tf.function graph compiled in
      Step 0 is reused, so only execution time is measured.

  ratio = tf_mean_post_compile / scipy_mean          (compile cost excluded)

Key design choices
──────────────────
  • Identical input pairs for scipy and TF → direct head-to-head comparison.
  • Warm-up uses a separate seed so no matrix-level results are accidentally
    cached inside qz_decomposition.
  • scipy receives one implicit warm-up from the rest of the test suite
    (LAPACK is already resident); additional scipy warm-up would be noise.
  • N_REPS policy (wall-clock budget):
        n ≤  10  →  20 reps   (TF call < 1 s;   total ≈ 20 s)
        n ≤  32  →  10 reps
        n ≤  64  →   5 reps
        n ≤ 150  →   3 reps   (TF call 1–10 min; total ≈ 3–30 min)
        n > 150  →   1 rep    (TF call can exceed 10 min on single CPU)

Assertions
──────────
  • ratio < RATIO_HARD_LIMIT (5 000×)  — regression guard only; expected
    post-compile ratios are 50–800× on a single CPU.
  • backward_error_A is a finite number  — output sanity check.

Marker policy
─────────────
  n ≤  64  →  no mark (included in default suite)
  n > 64   →  @pytest.mark.slow (excluded by default)

Running the tests
─────────────────
  pytest test_speed_no_compile.py -v -s                 # n ≤ 64, fast suite
  pytest test_speed_no_compile.py -v -s -m slow         # n > 64 only
  pytest test_speed_no_compile.py -v -s -m "slow or (not slow)"   # everything
  pytest test_speed_no_compile.py -v -s -k table        # summary table only
"""

import math
import time
import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pytest
import scipy.linalg
import tensorflow as tf

from qz_industrial import ConvergenceWarning, qz_decomposition


# ══════════════════════════════════════════════════════════════════════════════
# §0  Configuration
# ══════════════════════════════════════════════════════════════════════════════

#: Complete list of matrix dimensions to benchmark.
BENCH_SIZES: List[int] = [
    2, 3, 4, 5, 8, 10,
    16, 20, 32, 50, 64,
    100, 128, 150, 200, 250, 300,
]

#: Regression guard: post-compile TF / scipy ratio must stay below this.
#: NOT a performance goal — expected values on CPU are 50–800×.
RATIO_HARD_LIMIT: float = 5_000.0

#: Sizes in the fast (default) suite — no pytest mark required.
_FAST_SIZES: List[int] = [n for n in BENCH_SIZES if n <= 64]

#: Sizes that require @pytest.mark.slow (too slow for the default run).
_SLOW_SIZES: List[int] = [n for n in BENCH_SIZES if n > 64]


# ══════════════════════════════════════════════════════════════════════════════
# §1  Repetition policy
# ══════════════════════════════════════════════════════════════════════════════

def _n_reps(n: int) -> int:
    """
    Number of post-compile timed calls for matrix dimension n.

    The count decreases with n to keep per-parametrized-value wall-clock
    manageable on a single CPU:

        n ≤  10  →  20   (TF call ≪ 1 s each, high-precision statistics)
        n ≤  32  →  10
        n ≤  64  →   5
        n ≤ 150  →   3   (TF call 1–10 min)
        n > 150  →   1   (TF call can exceed 10 min)
    """
    if n <= 10:   return 20
    if n <= 32:   return 10
    if n <= 64:   return 5
    if n <= 150:  return 3
    return 1


# ══════════════════════════════════════════════════════════════════════════════
# §2  Data containers
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class _CallStats:
    """
    Descriptive statistics for a sequence of wall-clock measurements (seconds).
    Works correctly for n_reps = 1 (stdev → nan).
    """
    times: List[float] = field(default_factory=list)

    # ── Accessors ──────────────────────────────────────────────────────────

    @property
    def n_reps(self) -> int:
        return len(self.times)

    @property
    def mean(self) -> float:
        return sum(self.times) / self.n_reps if self.times else float("nan")

    @property
    def median(self) -> float:
        if not self.times:
            return float("nan")
        s = sorted(self.times)
        mid = len(s) // 2
        return (s[mid] + s[~mid]) / 2.0

    @property
    def minimum(self) -> float:
        return min(self.times) if self.times else float("nan")

    @property
    def maximum(self) -> float:
        return max(self.times) if self.times else float("nan")

    @property
    def stdev(self) -> float:
        if self.n_reps < 2:
            return float("nan")
        m = self.mean
        return math.sqrt(
            sum((t - m) ** 2 for t in self.times) / (self.n_reps - 1)
        )


@dataclass
class BenchRecord:
    """
    Complete benchmark result for one matrix dimension.

    Attributes
    ──────────
    n            : matrix dimension.
    n_reps       : number of timed calls (post-compile).
    compile_s    : one-time JIT cost in seconds (excluded from ratio).
    scipy_stats  : per-call wall-clock stats for scipy.
    tf_stats     : per-call wall-clock stats for TF (post-compile).
    tf_be_A      : ‖A − Q AA Zᴴ‖_F / ‖A‖_F from the last timed TF call.
    tf_be_B      : ‖B − Q BB Zᴴ‖_F / ‖B‖_F from the last timed TF call.
    tf_converged : whether the last timed TF call declared convergence.
    """
    n:            int
    n_reps:       int
    compile_s:    float
    scipy_stats:  _CallStats
    tf_stats:     _CallStats
    tf_be_A:      float
    tf_be_B:      float
    tf_converged: bool

    @property
    def ratio(self) -> float:
        """Post-compile mean(TF) / mean(scipy)."""
        return self.tf_stats.mean / max(self.scipy_stats.mean, 1e-12)

    @property
    def verdict(self) -> str:
        r = self.ratio
        if r < 50:                  return "excellent"
        if r < 200:                 return "expected"
        if r < 1_000:               return "acceptable"
        if r < RATIO_HARD_LIMIT:    return "slow"
        return "REGRESSION ✗"


# ══════════════════════════════════════════════════════════════════════════════
# §3  Low-level helpers
# ══════════════════════════════════════════════════════════════════════════════

def _make_pair(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return a fresh random complex128 (A, B) pair of shape (n, n)."""
    rng = np.random.default_rng(seed)
    A = (
        rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    ).astype(np.complex128)
    B = (
        rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    ).astype(np.complex128)
    return A, B


def _call_tf(A: np.ndarray, B: np.ndarray):
    """
    Single call to qz_decomposition with ConvergenceWarning suppressed.
    Returns the raw result object from qz_decomposition.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return qz_decomposition(
            tf.constant(A, dtype=tf.complex128),
            tf.constant(B, dtype=tf.complex128),
        )


# ══════════════════════════════════════════════════════════════════════════════
# §4  Benchmark engine
# ══════════════════════════════════════════════════════════════════════════════

def _run_benchmark(n: int, seed_base: int = 0) -> BenchRecord:
    """
    Execute the full three-step benchmark for dimension n.

    Step 0: Warm-up
        Generate (A_w, B_w) from a dedicated seed.  Time the first TF call
        (triggers @tf.function tracing / XLA compile).  This time is stored
        in compile_s but is NEVER included in the ratio computation.

    Step 1: scipy timing
        Pre-generate N_REPS(n) pairs from seeds {seed_base * K + n + 1, …}.
        For each pair, time scipy.linalg.qz(A, B, output="complex").

    Step 2: TF post-compile timing
        Iterate over the SAME pairs in the same order.  Time each
        qz_decomposition call.  The compiled graph from Step 0 is reused.

    Parameters
    ──────────
    n         : matrix dimension.
    seed_base : base for seed arithmetic — vary per test to get distinct runs.

    Returns
    ───────
    A fully populated BenchRecord.
    """
    n_reps = _n_reps(n)

    # Deterministic, non-overlapping seed spaces
    _K = 99_991          # large prime to prevent accidental seed collisions
    warmup_seed = seed_base * _K + n
    timed_seeds = [seed_base * _K + n + 1 + k for k in range(n_reps)]

    # ── Step 0: JIT warm-up (excluded from ratio) ─────────────────────────
    A_w, B_w = _make_pair(n, seed=warmup_seed)
    t_w0 = time.perf_counter()
    _call_tf(A_w, B_w)
    compile_s = time.perf_counter() - t_w0

    # ── Pre-generate shared matrix pairs ──────────────────────────────────
    # Both scipy and TF will operate on identical matrices, making the
    # comparison a direct head-to-head on the same numerical problems.
    pairs: List[Tuple[np.ndarray, np.ndarray]] = [
        _make_pair(n, s) for s in timed_seeds
    ]

    # ── Step 1: scipy timing ──────────────────────────────────────────────
    sp = _CallStats()
    for A, B in pairs:
        t0 = time.perf_counter()
        scipy.linalg.qz(A, B, output="complex")
        sp.times.append(time.perf_counter() - t0)

    # ── Step 2: TF post-compile timing ────────────────────────────────────
    tf_s = _CallStats()
    last_res = None
    for A, B in pairs:
        t0 = time.perf_counter()
        last_res = _call_tf(A, B)
        tf_s.times.append(time.perf_counter() - t0)

    assert last_res is not None
    be_A = float(last_res.backward_error_A.numpy())
    be_B = float(last_res.backward_error_B.numpy())
    conv = bool(last_res.converged.numpy())

    return BenchRecord(
        n=n,
        n_reps=n_reps,
        compile_s=compile_s,
        scipy_stats=sp,
        tf_stats=tf_s,
        tf_be_A=be_A,
        tf_be_B=be_B,
        tf_converged=conv,
    )


# ══════════════════════════════════════════════════════════════════════════════
# §5  pytest parametrize list
# ══════════════════════════════════════════════════════════════════════════════

#: Flat parametrize list: fast sizes unmarked; large sizes carry @pytest.mark.slow.
_ALL_PARAMS = (
    [pytest.param(n)                              for n in _FAST_SIZES]
    + [pytest.param(n, marks=pytest.mark.slow)    for n in _SLOW_SIZES]
)


# ══════════════════════════════════════════════════════════════════════════════
# §6  Test class
# ══════════════════════════════════════════════════════════════════════════════

class TestPostCompileSpeedVsScipy:
    """
    Post-compile speed comparison: TF-QZ vs scipy.linalg.qz, n = 2 … 300.

    JIT compilation is explicitly excluded from every reported timing figure
    and every assertion.  See module docstring for full methodology.
    """

    # ─────────────────────────────────────────────────────────────────────
    # Context banner
    # ─────────────────────────────────────────────────────────────────────

    def test_00_methodology_banner(self, capsys):
        """
        Print a methodology and context banner before the per-size results.
        No assertion — informational only.
        """
        banner = """
  ┌────────────────────────────────────────────────────────────────────────────┐
  │  POST-COMPILE SPEED · TF-QZ vs scipy.linalg.qz · n = 2 … 300             │
  │                                                                            │
  │  COMPILE TIME IS EXCLUDED FROM ALL RATIOS AND ASSERTIONS.                 │
  │  compile_s is printed for reference only.                                  │
  │                                                                            │
  │  Algorithm comparison:                                                     │
  │    scipy  →  one LAPACK zgges call (Fortran + BLAS level-3,               │
  │              cache-optimal, zero Python overhead).                         │
  │    TF-QZ  →  O(n²) scalar Givens kernel launches per QZ sweep             │
  │              × O(n) sweeps → O(n³) launches, each paying ~10 µs           │
  │              Python / TF dispatch overhead.  This overhead dominates       │
  │              the runtime for all n on a single CPU.                        │
  │                                                                            │
  │  Expected post-compile ratio:  50–800×  (single CPU).                     │
  │  Hard regression guard:       5 000×  (not a performance goal).           │
  │                                                                            │
  │  N_REPS policy:                                                            │
  │    n ≤  10 → 20 reps | n ≤  32 → 10 reps | n ≤  64 → 5 reps             │
  │    n ≤ 150 →  3 reps | n > 150 →  1 rep  (TF call > 10 min on CPU)       │
  │                                                                            │
  │  Sizes n > 64 are @pytest.mark.slow (excluded from the default run).      │
  └────────────────────────────────────────────────────────────────────────────┘"""
        with capsys.disabled():
            print(banner)

    # ─────────────────────────────────────────────────────────────────────
    # Core parametrized per-size test
    # ─────────────────────────────────────────────────────────────────────

    @pytest.mark.parametrize("n", _ALL_PARAMS)
    def test_speed_post_compile(self, n, capsys):
        """
        Benchmark TF-QZ vs scipy for a single matrix dimension n,
        with JIT compilation time excluded.

        Procedure
        ─────────
        1. One EXCLUDED warm-up call to qz_decomposition → triggers tracing.
        2. N_REPS(n) scipy calls on pre-generated pairs.
        3. N_REPS(n) TF calls on THE SAME pairs (post-compile execution only).

        Printed columns
        ───────────────
        compile  one-time JIT cost in seconds  [excluded from ratio]
        sp_mean  mean scipy call time (ms)
        sp_min   fastest scipy call (ms)
        sp_max   slowest scipy call (ms)
        tf_mean  mean TF post-compile call time (ms)
        tf_min   fastest TF call (ms)
        tf_max   slowest TF call (ms)
        ratio    tf_mean / sp_mean
        reps     timing repetitions
        be_A     ‖A − Q AA Zᴴ‖_F / ‖A‖_F from last timed call
        cv       ✓ converged  |  ~ max-sweeps reached

        Assertions
        ──────────
        • ratio < 5 000×   (regression guard)
        • be_A is a finite number  (output sanity)
        """
        rec = _run_benchmark(n, seed_base=7)

        sp  = rec.scipy_stats
        tfs = rec.tf_stats
        cv  = "✓" if rec.tf_converged else "~"

        with capsys.disabled():
            print(
                f"\n  n={n:4d}"
                f" | compile: {rec.compile_s:7.3f} s [excl.]"
                f" | sp_mean: {sp.mean    * 1e3:10.4f} ms"
                f"  sp_min: {sp.minimum  * 1e3:10.4f} ms"
                f"  sp_max: {sp.maximum  * 1e3:10.4f} ms"
                f" | tf_mean: {tfs.mean   * 1e3:10.4f} ms"
                f"  tf_min: {tfs.minimum * 1e3:10.4f} ms"
                f"  tf_max: {tfs.maximum * 1e3:10.4f} ms"
                f" | ratio: {rec.ratio:8.1f}×"
                f" | reps: {rec.n_reps:2d}"
                f" | be_A: {rec.tf_be_A:.2e}"
                f" | {cv}"
                f" | {rec.verdict}"
            )

        # ── Regression guard ──────────────────────────────────────────────
        assert rec.ratio < RATIO_HARD_LIMIT, (
            f"n={n}: post-compile ratio {rec.ratio:.1f}× exceeds "
            f"hard limit {RATIO_HARD_LIMIT:.0f}×\n"
            f"  scipy mean = {sp.mean  * 1e3:.4f} ms\n"
            f"  tf    mean = {tfs.mean * 1e3:.4f} ms\n"
            "  Possible causes: infinite loop in tf.while_loop, "
            "un-cached @tf.function retrace, changed convergence budget."
        )

        # ── Output finiteness ─────────────────────────────────────────────
        assert math.isfinite(rec.tf_be_A), (
            f"n={n}: backward error A is not finite (got {rec.tf_be_A!r}).\n"
            "  This indicates NaN/Inf propagation inside qz_decomposition."
        )

    # ─────────────────────────────────────────────────────────────────────
    # Full summary table (all sizes, one pass)
    # ─────────────────────────────────────────────────────────────────────

    @pytest.mark.slow
    def test_full_summary_table(self, capsys):
        """
        Run the complete benchmark for ALL n in BENCH_SIZES in a single pass
        and emit one comprehensive aligned table.

        This test is @pytest.mark.slow because it includes n = 100 … 300.
        Each row performs its own JIT warm-up followed by N_REPS(n) timed
        scipy and TF calls.

        If test_speed_post_compile has already run for some sizes (warming
        up the TF graph), the compile_s column for those sizes will reflect
        a cache hit (very short) rather than the true first-time compile cost.
        The ratio column is unaffected: it uses exclusively post-compile times
        in both cases.

        Table columns
        ─────────────
        n           matrix dimension
        reps        number of timed calls
        compile(s)  one-time JIT cost [EXCLUDED from ratio]
        sp_mean     mean scipy per-call time (ms)
        sp_min      fastest scipy call (ms)
        sp_max      slowest scipy call (ms)
        sp_std      scipy time std-dev (ms)  [nan if reps=1]
        tf_mean     mean TF post-compile time (ms)
        tf_min      fastest TF call (ms)
        tf_max      slowest TF call (ms)
        tf_std      TF time std-dev (ms)  [nan if reps=1]
        ratio       tf_mean / sp_mean  [compile excluded]
        be_A        ‖A − Q AA Zᴴ‖_F / ‖A‖_F
        be_B        ‖B − Q BB Zᴴ‖_F / ‖B‖_F
        cv          ✓ converged  |  ~ max-sweeps reached
        verdict     qualitative label
        """
        # ── Collect all records ───────────────────────────────────────────
        records: List[BenchRecord] = []
        for n in BENCH_SIZES:
            rec = _run_benchmark(n, seed_base=13)
            records.append(rec)

        # ── Build table strings ───────────────────────────────────────────
        # Format floats that may be nan (stdev when n_reps=1)
        def _fmt(v: float, fmt: str, unit: float = 1.0) -> str:
            if math.isnan(v):
                return "     n/a"
            return format(v * unit, fmt)

        col_hdr = (
            f"{'n':>6}"
            f"{'reps':>5}"
            f"{'compile(s)':>12}"
            f"{'sp_mean':>10}"
            f"{'sp_min':>9}"
            f"{'sp_max':>9}"
            f"{'sp_std':>9}"
            f"{'tf_mean':>10}"
            f"{'tf_min':>9}"
            f"{'tf_max':>9}"
            f"{'tf_std':>9}"
            f"{'ratio':>9}"
            f"{'be_A':>10}"
            f"{'be_B':>10}"
            f"{'cv':>4}"
            f"  verdict"
        )
        units_hdr = (
            f"{'':>6}"
            f"{'':>5}"
            f"{'':>12}"
            f"{'(ms)':>10}"
            f"{'(ms)':>9}"
            f"{'(ms)':>9}"
            f"{'(ms)':>9}"
            f"{'(ms)':>10}"
            f"{'(ms)':>9}"
            f"{'(ms)':>9}"
            f"{'(ms)':>9}"
            f"{'(×)':>9}"
            f"{'':>10}"
            f"{'':>10}"
            f"{'':>4}"
        )
        sep = "─" * len(col_hdr)

        rows: List[str] = []
        for r in records:
            sp  = r.scipy_stats
            tfs = r.tf_stats
            cv  = "✓" if r.tf_converged else "~"
            ms  = 1e3  # seconds → milliseconds

            rows.append(
                f"{r.n:>6}"
                f"{r.n_reps:>5}"
                f"{r.compile_s:>12.3f}"
                f"{sp.mean    * ms:>10.4f}"
                f"{sp.minimum * ms:>9.4f}"
                f"{sp.maximum * ms:>9.4f}"
                f"{_fmt(sp.stdev * ms, '>9.4f'):>9}"
                f"{tfs.mean    * ms:>10.4f}"
                f"{tfs.minimum * ms:>9.4f}"
                f"{tfs.maximum * ms:>9.4f}"
                f"{_fmt(tfs.stdev * ms, '>9.4f'):>9}"
                f"{r.ratio:>8.1f}×"
                f"{r.tf_be_A:>10.2e}"
                f"{r.tf_be_B:>10.2e}"
                f"{cv:>4}"
                f"  {r.verdict}"
            )

        # ── Print ─────────────────────────────────────────────────────────
        with capsys.disabled():
            print(f"\n{col_hdr}")
            print(f"{units_hdr}")
            print(sep)
            for row in rows:
                print(row)
            print()

            # Compact ratio-only summary for quick reading
            print("  Quick ratio summary  (tf_mean / sp_mean, compile excluded):")
            print("  " + "─" * 62)
            for r in records:
                bar_len = min(int(math.log10(max(r.ratio, 1.01)) * 12), 50)
                bar = "█" * bar_len
                print(f"  n={r.n:4d}  {r.ratio:7.1f}×  {bar:<50}  {r.verdict}")
            print()

        # ── Assertions on all records ─────────────────────────────────────
        for r in records:
            assert math.isfinite(r.tf_be_A), (
                f"n={r.n}: backward error A is not finite ({r.tf_be_A!r})"
            )
            assert math.isfinite(r.tf_be_B), (
                f"n={r.n}: backward error B is not finite ({r.tf_be_B!r})"
            )
            assert r.ratio < RATIO_HARD_LIMIT, (
                f"n={r.n}: ratio {r.ratio:.1f}× exceeds {RATIO_HARD_LIMIT:.0f}×\n"
                f"  scipy mean = {r.scipy_stats.mean * 1e3:.4f} ms\n"
                f"  tf    mean = {r.tf_stats.mean    * 1e3:.4f} ms"
            )