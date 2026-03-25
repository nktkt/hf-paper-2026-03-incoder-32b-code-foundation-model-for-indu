"""Tests for task normalization."""

from incoder.task import (
    IndustrialDomain,
    IndustrialTask,
    create_cad_task,
    create_chip_design_task,
    create_embedded_task,
    create_gpu_optimization_task,
)


class TestIndustrialTask:
    def test_to_prompt(self):
        task = IndustrialTask(
            description="Build a 4-bit adder",
            interface="module adder(input [3:0] a, b, output [4:0] sum);",
            platform="Icarus Verilog",
        )
        prompt = task.to_prompt()
        assert "4-bit adder" in prompt
        assert "Interface Constraints" in prompt
        assert "Solution" in prompt

    def test_validate_complete(self):
        task = IndustrialTask(description="test", platform="test")
        assert len(task.validate()) == 0

    def test_validate_incomplete(self):
        task = IndustrialTask(description="", platform="")
        issues = task.validate()
        assert len(issues) == 2


class TestFactoryFunctions:
    def test_chip_design(self):
        task = create_chip_design_task("Build ALU", "module alu(...);")
        assert task.domain == IndustrialDomain.CHIP_DESIGN
        assert "iverilog" in task.dependencies

    def test_gpu(self):
        task = create_gpu_optimization_task("MatMul", "__global__ void matmul()")
        assert task.domain == IndustrialDomain.GPU_OPTIMIZATION
        assert "nvcc" in task.dependencies

    def test_embedded(self):
        task = create_embedded_task("Blink LED", "GPIOA")
        assert task.domain == IndustrialDomain.EMBEDDED_SYSTEMS

    def test_cad(self):
        task = create_cad_task("Create box")
        assert task.domain == IndustrialDomain.CAD_MODELING
        assert "cadquery" in task.dependencies
