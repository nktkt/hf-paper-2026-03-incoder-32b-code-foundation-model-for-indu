"""Domain-specific prompt templates for industrial code generation.

Templates for each of the 4 industrial domains covered by InCoder-32B:
- Chip Design (Verilog/SystemVerilog)
- GPU Kernel Optimization (CUDA/Triton)
- Embedded Systems (C for ARM)
- 3D CAD Modeling (CadQuery)
"""

from __future__ import annotations

CHIP_DESIGN_TEMPLATE = """\
You are an expert hardware design engineer. Generate synthesizable \
Verilog/SystemVerilog code for the following specification.

### Specification
{description}

### Module Interface
{interface}

### Requirements
- Code must be synthesizable (no initial blocks except in testbenches)
- Follow standard Verilog-2005 / SystemVerilog conventions
- Include appropriate comments for complex logic
- Target: {platform}

### Verilog Code
```verilog
"""

GPU_OPTIMIZATION_TEMPLATE = """\
You are an expert GPU kernel engineer. Write an optimized {language} kernel \
for the following operation.

### Operation
{description}

### Kernel Signature
{interface}

### Requirements
- Maximize throughput on {platform}
- Use shared memory and coalesced access patterns where beneficial
- Handle edge cases (non-power-of-2 sizes, etc.)
- The kernel must produce numerically correct results

### {language} Kernel
```{lang_lower}
"""

EMBEDDED_TEMPLATE = """\
You are an expert embedded systems engineer. Write C code for the \
following task targeting {platform}.

### Task
{description}

### Hardware Interface
{interface}

### Requirements
- Bare-metal C (no OS assumed unless specified)
- Minimize memory footprint and stack usage
- Handle hardware register access with volatile pointers
- Include proper initialization sequences

### C Code
```c
"""

CAD_TEMPLATE = """\
You are an expert CAD engineer. Write CadQuery Python code to create \
the following 3D model.

### Description
{description}

### Constraints
{interface}

### Requirements
- Use CadQuery API (import cadquery as cq)
- The final result should be stored in variable 'result'
- Ensure the model is a valid solid (watertight)
- Use parametric design where appropriate

### CadQuery Code
```python
"""

CODE_REPAIR_TEMPLATE = """\
You are an expert code debugger. The following {language} code has an error. \
Analyze the error and provide a corrected version.

### Original Code
```{lang_lower}
{code}
```

### Error Output
```
{error}
```

### Analysis and Fix
"""


def format_chip_design_prompt(
    description: str,
    interface: str,
    platform: str = "Icarus Verilog / Verilator",
) -> str:
    """Format a chip design prompt."""
    return CHIP_DESIGN_TEMPLATE.format(
        description=description, interface=interface, platform=platform
    )


def format_gpu_prompt(
    description: str,
    interface: str,
    language: str = "CUDA",
    platform: str = "NVIDIA A100",
) -> str:
    """Format a GPU optimization prompt."""
    return GPU_OPTIMIZATION_TEMPLATE.format(
        description=description,
        interface=interface,
        language=language,
        lang_lower=language.lower(),
        platform=platform,
    )


def format_embedded_prompt(
    description: str,
    interface: str,
    platform: str = "STM32F407 ARM Cortex-M4",
) -> str:
    """Format an embedded systems prompt."""
    return EMBEDDED_TEMPLATE.format(
        description=description, interface=interface, platform=platform
    )


def format_cad_prompt(description: str, constraints: str = "") -> str:
    """Format a 3D CAD modeling prompt."""
    return CAD_TEMPLATE.format(description=description, interface=constraints or "None")


def format_repair_prompt(
    code: str, error: str, language: str = "Verilog"
) -> str:
    """Format a code repair prompt."""
    return CODE_REPAIR_TEMPLATE.format(
        code=code, error=error, language=language, lang_lower=language.lower()
    )
