"""Execution verification framework for industrial code.

Provides interfaces for verifying generated code against test suites.
Actual execution requires domain-specific tools (Icarus Verilog, nvcc, etc.)
to be installed locally.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class VerificationResult:
    """Result of code verification."""

    compiles: bool
    tests_pass: bool
    compile_output: str = ""
    test_output: str = ""
    error_message: str = ""
    execution_time_ms: float = 0.0


def verify_verilog(
    code: str,
    testbench: str = "",
    tool: str = "iverilog",
    timeout: int = 30,
) -> VerificationResult:
    """Verify Verilog code using Icarus Verilog or Verilator.

    Args:
        code: Verilog source code
        testbench: Optional testbench code
        tool: "iverilog" or "verilator"
        timeout: Execution timeout in seconds

    Returns:
        VerificationResult
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "design.v"
        src_path.write_text(code)

        files = [str(src_path)]
        if testbench:
            tb_path = Path(tmpdir) / "testbench.v"
            tb_path.write_text(testbench)
            files.append(str(tb_path))

        out_path = Path(tmpdir) / "a.out"

        # Compile
        try:
            compile_cmd = [tool] + files + ["-o", str(out_path)]
            result = subprocess.run(
                compile_cmd, capture_output=True, text=True, timeout=timeout
            )
            if result.returncode != 0:
                return VerificationResult(
                    compiles=False,
                    tests_pass=False,
                    compile_output=result.stderr,
                    error_message=f"Compilation failed: {result.stderr[:500]}",
                )
        except FileNotFoundError:
            return VerificationResult(
                compiles=False,
                tests_pass=False,
                error_message=f"Tool '{tool}' not found. Install with: apt install {tool}",
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(
                compiles=False, tests_pass=False, error_message="Compilation timed out"
            )

        # Run simulation
        if not testbench:
            return VerificationResult(compiles=True, tests_pass=False,
                                      error_message="No testbench provided")

        try:
            sim_result = subprocess.run(
                [str(out_path)], capture_output=True, text=True, timeout=timeout
            )
            tests_pass = sim_result.returncode == 0 and "FAIL" not in sim_result.stdout.upper()
            return VerificationResult(
                compiles=True,
                tests_pass=tests_pass,
                test_output=sim_result.stdout[:2000],
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(
                compiles=True, tests_pass=False, error_message="Simulation timed out"
            )

    return VerificationResult(compiles=False, tests_pass=False)


def verify_python(code: str, test_code: str = "", timeout: int = 30) -> VerificationResult:
    """Verify Python code (used for CadQuery, Triton, etc.).

    Args:
        code: Python source code
        test_code: Optional test code to append
        timeout: Execution timeout

    Returns:
        VerificationResult
    """
    full_code = code
    if test_code:
        full_code += "\n\n" + test_code

    try:
        result = subprocess.run(
            ["python3", "-c", full_code],
            capture_output=True, text=True, timeout=timeout,
        )
        compiles = "SyntaxError" not in result.stderr
        tests_pass = result.returncode == 0

        return VerificationResult(
            compiles=compiles,
            tests_pass=tests_pass,
            compile_output=result.stderr[:1000] if not compiles else "",
            test_output=result.stdout[:1000],
            error_message=result.stderr[:500] if not tests_pass else "",
        )
    except FileNotFoundError:
        return VerificationResult(
            compiles=False, tests_pass=False, error_message="python3 not found"
        )
    except subprocess.TimeoutExpired:
        return VerificationResult(
            compiles=False, tests_pass=False, error_message="Execution timed out"
        )


def verify_c(
    code: str,
    compiler: str = "gcc",
    flags: list[str] | None = None,
    test_input: str = "",
    timeout: int = 30,
) -> VerificationResult:
    """Verify C code compilation and execution.

    Args:
        code: C source code
        compiler: Compiler to use
        flags: Compilation flags
        test_input: Input to provide via stdin
        timeout: Timeout in seconds

    Returns:
        VerificationResult
    """
    if flags is None:
        flags = ["-Wall", "-O2"]

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "main.c"
        src_path.write_text(code)
        out_path = Path(tmpdir) / "a.out"

        try:
            compile_result = subprocess.run(
                [compiler] + flags + [str(src_path), "-o", str(out_path)],
                capture_output=True, text=True, timeout=timeout,
            )
            if compile_result.returncode != 0:
                return VerificationResult(
                    compiles=False, tests_pass=False,
                    compile_output=compile_result.stderr[:500],
                    error_message=f"Compilation failed: {compile_result.stderr[:300]}",
                )
        except FileNotFoundError:
            return VerificationResult(
                compiles=False, tests_pass=False,
                error_message=f"Compiler '{compiler}' not found",
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(
                compiles=False, tests_pass=False, error_message="Compilation timed out"
            )

        try:
            run_result = subprocess.run(
                [str(out_path)],
                input=test_input, capture_output=True, text=True, timeout=timeout,
            )
            return VerificationResult(
                compiles=True,
                tests_pass=run_result.returncode == 0,
                test_output=run_result.stdout[:1000],
                error_message=run_result.stderr[:500] if run_result.returncode != 0 else "",
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(
                compiles=True, tests_pass=False, error_message="Execution timed out"
            )
