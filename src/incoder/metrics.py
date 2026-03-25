"""Evaluation metrics for industrial code benchmarks.

Implements all metrics from the paper:
- VeriScope scoring (0/50/100)
- Syn@k / Func@k for hardware verification
- fast_p for GPU kernel benchmarks
- Pass@k for general code generation
- Fix rate for code repair
- IoU for 3D CAD evaluation
- Compilation success rate
"""

from __future__ import annotations

import math


def veriscope_score(compiles: bool, tests_pass: bool) -> int:
    """VeriScope scoring: 0 (compile fail) / 50 (test fail) / 100 (pass).

    From the paper: "scoring 0/50/100 for compile failure/test failure/pass"
    """
    if not compiles:
        return 0
    if not tests_pass:
        return 50
    return 100


def syn_at_k(results: list[bool], k: int | None = None) -> float:
    """Syn@k: Fraction of syntactically correct candidates.

    Used for RealBench hardware verification.

    Args:
        results: List of bool indicating syntactic correctness per candidate
        k: Number of candidates to consider (default: all)

    Returns:
        Fraction of correct candidates in [0, 1]
    """
    if k is not None:
        results = results[:k]
    if not results:
        return 0.0
    return sum(results) / len(results)


def func_at_k(results: list[bool], k: int | None = None) -> float:
    """Func@k: Fraction of functionally correct candidates.

    Same as Syn@k but checks testbench pass instead of just compilation.
    """
    return syn_at_k(results, k)  # Same computation, different validation level


def pass_at_k(n: int, c: int, k: int) -> float:
    """Pass@k: Unbiased estimator for code generation.

    pass@k = 1 - C(n-c, k) / C(n, k)

    Args:
        n: Total number of generated samples
        c: Number of correct samples
        k: k value

    Returns:
        pass@k estimate
    """
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(range(n - c, n - c - k, -1)) / math.prod(range(n, n - k, -1))


def fast_p(
    correct: list[bool],
    speedups: list[float],
    p: float = 1.0,
) -> float:
    """fast_p: Fraction correct AND faster than threshold p.

    From KernelBench: "fast_p (fraction correct AND faster than threshold p)"

    Args:
        correct: Whether each candidate is functionally correct
        speedups: Speedup factor relative to baseline for each candidate
        p: Speed threshold (1.0 = at least as fast as baseline)

    Returns:
        Fraction of candidates that are both correct and fast enough
    """
    if not correct:
        return 0.0
    count = sum(1 for c, s in zip(correct, speedups) if c and s >= p)
    return count / len(correct)


def fix_rate(fixed: list[bool]) -> float:
    """Fix rate: Fraction of successfully repaired code samples.

    From VeriRepair benchmark.

    Args:
        fixed: Whether each repair attempt was successful

    Returns:
        Fraction successfully fixed
    """
    if not fixed:
        return 0.0
    return sum(fixed) / len(fixed)


def compilation_success_rate(results: list[bool]) -> float:
    """Compilation success rate.

    Used for CAD-Coder and general code benchmarks.
    """
    if not results:
        return 0.0
    return sum(results) / len(results)


def volumetric_iou(volume_pred: float, volume_gt: float, volume_intersection: float) -> float:
    """Volumetric IoU for 3D CAD evaluation.

    IoU = V_intersection / V_union
    V_union = V_pred + V_gt - V_intersection

    Args:
        volume_pred: Volume of predicted 3D model
        volume_gt: Volume of ground truth model
        volume_intersection: Volume of intersection

    Returns:
        IoU in [0, 1]
    """
    union = volume_pred + volume_gt - volume_intersection
    if union <= 0:
        return 0.0
    return max(0.0, min(1.0, volume_intersection / union))


def average_speedup(speedups: list[float]) -> float:
    """Average speedup relative to baseline.

    Used for SuperCoder x86-64 assembly benchmark.
    """
    if not speedups:
        return 0.0
    return sum(speedups) / len(speedups)


def archxbench_score(
    n_correct: int, total_candidates: int, assertion_pass_pct: float
) -> tuple[int, float]:
    """ArchXBench scoring format (n, t).

    n: number of syntactically correct candidates out of total
    t: testbench assertion pass percentage

    Returns:
        (n, t) tuple
    """
    return (n_correct, assertion_pass_pct)
