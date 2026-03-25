"""Task normalization for industrial code generation.

The paper defines a 5-component task format for execution-grounded SFT:
1. Natural language requirement description
2. Interface constraints (ports, signatures, contracts)
3. Target platform and toolchain specifications
4. Dependency configurations
5. Verification scripts
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class IndustrialDomain(Enum):
    """Industrial domains covered by InCoder-32B."""

    CHIP_DESIGN = "chip_design"
    GPU_OPTIMIZATION = "gpu_optimization"
    EMBEDDED_SYSTEMS = "embedded_systems"
    CODE_OPTIMIZATION = "code_optimization"
    CAD_MODELING = "cad_modeling"


@dataclass
class IndustrialTask:
    """Normalized industrial coding task (5-component format).

    Based on the paper's task normalization for execution-grounded
    post-training (Section 3.3).
    """

    # Component 1: Natural language requirement
    description: str

    # Component 2: Interface constraints
    interface: str = ""

    # Component 3: Target platform and toolchain
    platform: str = ""

    # Component 4: Dependencies
    dependencies: list[str] = field(default_factory=list)

    # Component 5: Verification script
    verification: str = ""

    # Metadata
    domain: IndustrialDomain = IndustrialDomain.CHIP_DESIGN
    difficulty: int = 1  # 1-5

    def to_prompt(self) -> str:
        """Convert task to a structured prompt for the model."""
        parts = [f"### Task Description\n{self.description}"]

        if self.interface:
            parts.append(f"\n### Interface Constraints\n{self.interface}")

        if self.platform:
            parts.append(f"\n### Target Platform\n{self.platform}")

        if self.dependencies:
            deps = ", ".join(self.dependencies)
            parts.append(f"\n### Dependencies\n{deps}")

        if self.verification:
            parts.append(f"\n### Verification\n{self.verification}")

        parts.append("\n### Solution\n")
        return "\n".join(parts)

    def validate(self) -> list[str]:
        """Validate task completeness. Returns list of issues."""
        issues: list[str] = []
        if not self.description.strip():
            issues.append("Description is empty")
        if not self.platform.strip():
            issues.append("Target platform not specified")
        return issues


def create_chip_design_task(
    description: str,
    module_interface: str,
    testbench: str = "",
    difficulty: int = 1,
) -> IndustrialTask:
    """Create a chip design (Verilog) task."""
    return IndustrialTask(
        description=description,
        interface=module_interface,
        platform="Verilog/SystemVerilog, Icarus Verilog / Verilator",
        dependencies=["iverilog", "verilator"],
        verification=testbench,
        domain=IndustrialDomain.CHIP_DESIGN,
        difficulty=difficulty,
    )


def create_gpu_optimization_task(
    description: str,
    kernel_signature: str,
    reference_impl: str = "",
    difficulty: int = 1,
) -> IndustrialTask:
    """Create a GPU kernel optimization task."""
    return IndustrialTask(
        description=description,
        interface=kernel_signature,
        platform="CUDA / Triton, NVIDIA A100",
        dependencies=["nvcc", "torch", "triton"],
        verification=reference_impl,
        domain=IndustrialDomain.GPU_OPTIMIZATION,
        difficulty=difficulty,
    )


def create_embedded_task(
    description: str,
    hardware_interface: str,
    test_script: str = "",
    difficulty: int = 1,
) -> IndustrialTask:
    """Create an embedded systems (C) task."""
    return IndustrialTask(
        description=description,
        interface=hardware_interface,
        platform="STM32F407 ARM Cortex-M4, Renode simulator",
        dependencies=["arm-none-eabi-gcc", "renode"],
        verification=test_script,
        domain=IndustrialDomain.EMBEDDED_SYSTEMS,
        difficulty=difficulty,
    )


def create_cad_task(
    description: str,
    constraints: str = "",
    reference_model: str = "",
    difficulty: int = 1,
) -> IndustrialTask:
    """Create a 3D CAD modeling task."""
    return IndustrialTask(
        description=description,
        interface=constraints,
        platform="CadQuery, OpenCascade kernel",
        dependencies=["cadquery"],
        verification=reference_model,
        domain=IndustrialDomain.CAD_MODELING,
        difficulty=difficulty,
    )
