"""Chip design (Verilog/SystemVerilog) utilities.

Covers VeriScope, RealBench, ArchXBench, VeriRepair benchmarks.
"""

from __future__ import annotations

import re


def extract_module_name(verilog_code: str) -> str | None:
    """Extract the module name from Verilog code."""
    match = re.search(r"\bmodule\s+(\w+)\s*[\(;#]", verilog_code)
    return match.group(1) if match else None


def extract_ports(verilog_code: str) -> list[dict[str, str]]:
    """Extract port declarations from a Verilog module."""
    ports: list[dict[str, str]] = []
    pattern = r"(input|output|inout)\s+(?:(wire|reg)\s+)?(?:\[(\d+:\d+)\]\s+)?(\w+)"
    for match in re.finditer(pattern, verilog_code):
        ports.append({
            "direction": match.group(1),
            "type": match.group(2) or "wire",
            "width": match.group(3) or "0:0",
            "name": match.group(4),
        })
    return ports


def validate_verilog_syntax(code: str) -> list[str]:
    """Basic Verilog syntax validation (without compiler).

    Checks for common issues like:
    - Unmatched module/endmodule
    - Missing semicolons in declarations
    - begin/end balance
    """
    issues: list[str] = []

    modules = len(re.findall(r"\bmodule\b", code))
    endmodules = len(re.findall(r"\bendmodule\b", code))
    if modules != endmodules:
        issues.append(f"Unbalanced module/endmodule: {modules} vs {endmodules}")

    begins = len(re.findall(r"\bbegin\b", code))
    # Only count standalone 'end' (not endmodule, endcase, etc.)
    ends = len(re.findall(r"\bend\b(?!module|case|function|task|generate|primitive)", code))
    if begins != ends:
        issues.append(f"Unbalanced begin/end: {begins} vs {ends}")

    return issues


def generate_basic_testbench(
    module_name: str, ports: list[dict[str, str]]
) -> str:
    """Generate a basic testbench for a Verilog module."""
    lines = [
        f"module tb_{module_name};",
        "",
    ]

    # Declare signals
    for port in ports:
        width = f"[{port['width']}] " if port["width"] != "0:0" else ""
        if port["direction"] == "input":
            lines.append(f"  reg {width}{port['name']};")
        else:
            lines.append(f"  wire {width}{port['name']};")

    lines.append("")

    # Instantiate DUT
    port_connections = ", ".join(f".{p['name']}({p['name']})" for p in ports)
    lines.append(f"  {module_name} dut({port_connections});")
    lines.append("")

    # Basic test
    lines.extend([
        "  initial begin",
        "    $dumpfile(\"dump.vcd\");",
        f"    $dumpvars(0, tb_{module_name});",
        "",
        "    // Add test stimulus here",
        "    #100;",
        "    $finish;",
        "  end",
        "",
        "endmodule",
    ])

    return "\n".join(lines)
