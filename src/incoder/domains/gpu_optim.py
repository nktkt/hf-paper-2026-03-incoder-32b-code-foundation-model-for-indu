"""GPU kernel optimization (CUDA/Triton) utilities.

Covers KernelBench and TritonBench benchmarks.
"""

from __future__ import annotations

import re


def extract_kernel_name(cuda_code: str) -> str | None:
    """Extract CUDA kernel function name."""
    match = re.search(r"__global__\s+void\s+(\w+)", cuda_code)
    return match.group(1) if match else None


def extract_triton_kernel_name(triton_code: str) -> str | None:
    """Extract Triton kernel function name."""
    match = re.search(r"@triton\.jit\s*\ndef\s+(\w+)", triton_code)
    if not match:
        match = re.search(r"@triton\.autotune.*\ndef\s+(\w+)", triton_code, re.DOTALL)
    return match.group(1) if match else None


def validate_cuda_syntax(code: str) -> list[str]:
    """Basic CUDA syntax validation."""
    issues: list[str] = []
    if "__global__" not in code and "__device__" not in code:
        issues.append("No CUDA kernel or device function found")

    braces_open = code.count("{")
    braces_close = code.count("}")
    if braces_open != braces_close:
        issues.append(f"Unbalanced braces: {braces_open} open, {braces_close} close")

    return issues


def compute_speedup(baseline_ms: float, optimized_ms: float) -> float:
    """Compute kernel speedup factor.

    Args:
        baseline_ms: Baseline execution time in milliseconds
        optimized_ms: Optimized execution time in milliseconds

    Returns:
        Speedup factor (>1.0 means faster)
    """
    if optimized_ms <= 0:
        return 0.0
    return baseline_ms / optimized_ms


def generate_cuda_benchmark_wrapper(kernel_name: str, args: str = "") -> str:
    """Generate a basic CUDA benchmarking wrapper."""
    return f"""\
#include <stdio.h>
#include <cuda_runtime.h>

// Include kernel definition here

int main() {{
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Allocate and initialize data here

    cudaEventRecord(start);
    {kernel_name}<<<grid, block>>>({args});
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("Kernel time: %.3f ms\\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 0;
}}
"""
