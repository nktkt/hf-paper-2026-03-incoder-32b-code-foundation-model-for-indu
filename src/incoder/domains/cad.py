"""3D CAD modeling (CadQuery) utilities.

Covers CAD-Coder benchmark for text-to-CadQuery-3D generation.
"""

from __future__ import annotations

import re


def validate_cadquery_syntax(code: str) -> list[str]:
    """Basic validation for CadQuery Python code."""
    issues: list[str] = []

    if "cadquery" not in code and "cq." not in code:
        issues.append("No CadQuery import or usage found")

    if "result" not in code:
        issues.append("No 'result' variable found (expected for CadQuery output)")

    # Check for common CadQuery patterns
    valid_ops = ["box", "cylinder", "sphere", "extrude", "cut", "fuse", "shell", "fillet"]
    has_operation = any(op in code.lower() for op in valid_ops)
    if not has_operation and "Workplane" not in code:
        issues.append("No CadQuery modeling operations found")

    return issues


def extract_cadquery_result_var(code: str) -> str | None:
    """Extract the name of the result variable."""
    match = re.search(r"(\w+)\s*=\s*cq\.", code)
    return match.group(1) if match else None


def generate_cadquery_test(code: str) -> str:
    """Generate a test script for CadQuery code.

    Tests that the code produces a valid solid.
    """
    return f"""\
{code}

# Validation
assert result is not None, "result is None"
solid = result.val()
assert solid is not None, "No solid produced"
bb = result.val().BoundingBox()
assert bb.xlen > 0 and bb.ylen > 0 and bb.zlen > 0, "Degenerate bounding box"
print(f"Bounding box: {{bb.xlen:.3f}} x {{bb.ylen:.3f}} x {{bb.zlen:.3f}}")
print("Validation passed")
"""
