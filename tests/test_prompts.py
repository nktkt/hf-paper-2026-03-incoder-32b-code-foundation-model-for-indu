"""Tests for prompt templates."""

from incoder.prompts import (
    format_cad_prompt,
    format_chip_design_prompt,
    format_embedded_prompt,
    format_gpu_prompt,
    format_repair_prompt,
)


class TestChipDesignPrompt:
    def test_contains_verilog(self):
        p = format_chip_design_prompt("Build an adder", "module adder(input a, output sum);")
        assert "verilog" in p.lower()
        assert "adder" in p

    def test_contains_interface(self):
        p = format_chip_design_prompt("Build MUX", "module mux(input sel)")
        assert "mux" in p


class TestGPUPrompt:
    def test_cuda(self):
        p = format_gpu_prompt("Matrix multiply", "__global__ void matmul()", "CUDA")
        assert "CUDA" in p
        assert "matmul" in p

    def test_triton(self):
        p = format_gpu_prompt("Softmax", "def softmax_kernel()", "Triton")
        assert "Triton" in p


class TestEmbeddedPrompt:
    def test_contains_platform(self):
        p = format_embedded_prompt("Blink LED", "GPIOA pin 5")
        assert "STM32" in p or "ARM" in p

    def test_contains_task(self):
        p = format_embedded_prompt("UART init", "USART1")
        assert "UART" in p


class TestCADPrompt:
    def test_contains_cadquery(self):
        p = format_cad_prompt("Create a box 10x20x30mm")
        assert "CadQuery" in p or "cadquery" in p

    def test_constraints(self):
        p = format_cad_prompt("Create bracket", "M6 bolt holes")
        assert "M6" in p


class TestRepairPrompt:
    def test_contains_error(self):
        p = format_repair_prompt("module foo;", "syntax error near ';'", "Verilog")
        assert "syntax error" in p
        assert "Verilog" in p
