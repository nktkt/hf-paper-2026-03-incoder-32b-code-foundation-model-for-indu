"""Tests for domain-specific utilities."""

from incoder.domains.cad import extract_cadquery_result_var, validate_cadquery_syntax
from incoder.domains.chip_design import (
    extract_module_name,
    extract_ports,
    generate_basic_testbench,
    validate_verilog_syntax,
)
from incoder.domains.embedded import (
    extract_includes,
    identify_peripherals_used,
    validate_embedded_c,
)
from incoder.domains.gpu_optim import (
    compute_speedup,
    extract_kernel_name,
    extract_triton_kernel_name,
    validate_cuda_syntax,
)


class TestChipDesign:
    def test_extract_module_name(self):
        assert extract_module_name("module adder(input a);") == "adder"
        assert extract_module_name("no module here") is None

    def test_extract_ports(self):
        code = "module foo(input wire [7:0] data, output reg result);"
        ports = extract_ports(code)
        assert len(ports) == 2
        assert ports[0]["name"] == "data"
        assert ports[0]["direction"] == "input"

    def test_validate_balanced(self):
        code = "module foo; endmodule"
        assert len(validate_verilog_syntax(code)) == 0

    def test_validate_unbalanced(self):
        code = "module foo; module bar; endmodule"
        issues = validate_verilog_syntax(code)
        assert len(issues) > 0

    def test_generate_testbench(self):
        ports = [
            {"direction": "input", "width": "0:0", "name": "clk"},
            {"direction": "output", "width": "7:0", "name": "data"},
        ]
        tb = generate_basic_testbench("counter", ports)
        assert "tb_counter" in tb
        assert "counter dut" in tb


class TestGPUOptim:
    def test_extract_cuda_kernel(self):
        assert extract_kernel_name("__global__ void matmul()") == "matmul"
        assert extract_kernel_name("void foo()") is None

    def test_extract_triton_kernel(self):
        code = "@triton.jit\ndef softmax_kernel(x):"
        assert extract_triton_kernel_name(code) == "softmax_kernel"

    def test_validate_cuda(self):
        assert len(validate_cuda_syntax("__global__ void k() {}")) == 0
        assert len(validate_cuda_syntax("void foo() {}")) > 0

    def test_speedup(self):
        assert compute_speedup(10.0, 5.0) == 2.0
        assert compute_speedup(10.0, 0.0) == 0.0


class TestEmbedded:
    def test_validate_good(self):
        code = "volatile uint32_t *GPIOA = (volatile uint32_t*)0x40020000;\nvoid main() {}"
        issues = validate_embedded_c(code)
        assert len(issues) == 0

    def test_validate_no_volatile(self):
        code = "uint32_t *GPIOA;\nvoid main() {}"
        issues = validate_embedded_c(code)
        assert any("volatile" in i for i in issues)

    def test_extract_includes(self):
        code = '#include <stdio.h>\n#include "stm32f4xx.h"'
        includes = extract_includes(code)
        assert "stdio.h" in includes
        assert "stm32f4xx.h" in includes

    def test_identify_peripherals(self):
        code = "GPIOA->ODR = 0x01;\nUSART1->BRR = 0x1A1;"
        peripherals = identify_peripherals_used(code)
        assert "GPIOA" in peripherals
        assert "USART1" in peripherals


class TestCAD:
    def test_validate_good(self):
        code = "import cadquery as cq\nresult = cq.Workplane('XY').box(1, 1, 1)"
        issues = validate_cadquery_syntax(code)
        assert len(issues) == 0

    def test_validate_missing_result(self):
        code = "import cadquery as cq\nx = cq.Workplane('XY').box(1, 1, 1)"
        issues = validate_cadquery_syntax(code)
        assert any("result" in i for i in issues)

    def test_extract_result_var(self):
        code = "result = cq.Workplane('XY').box(1, 1, 1)"
        assert extract_cadquery_result_var(code) == "result"
