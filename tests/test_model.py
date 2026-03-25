"""Tests for the model wrapper."""

from incoder.model import (
    FIM_MIDDLE,
    FIM_PREFIX,
    FIM_SUFFIX,
    GenerationConfig,
    InCoderModel,
    format_completion_prompt,
    format_fim_prompt,
)


class TestFIMFormat:
    def test_fim_prompt(self):
        prompt = format_fim_prompt("def add(a, b):\n    ", "\n    return result")
        assert FIM_PREFIX in prompt
        assert FIM_SUFFIX in prompt
        assert FIM_MIDDLE in prompt
        assert "def add" in prompt

    def test_completion_prompt(self):
        prompt = format_completion_prompt("def foo():", "Complete this function")
        assert "Instruction" in prompt
        assert "foo" in prompt

    def test_completion_no_instruction(self):
        prompt = format_completion_prompt("x = 1")
        assert prompt == "x = 1"


class TestMockModel:
    def test_generate(self):
        model = InCoderModel(mock=True)
        results = model.generate("def hello():")
        assert len(results) == 1
        assert isinstance(results[0], str)

    def test_fim(self):
        model = InCoderModel(mock=True)
        results = model.complete_fim("def add(a, b):\n    ", "\nprint(add(1, 2))")
        assert len(results) == 1
        assert "FIM" in results[0] or "mock" in results[0]

    def test_verilog_mock(self):
        model = InCoderModel(mock=True)
        results = model.generate("module adder")
        assert "Verilog" in results[0] or "verilog" in results[0].lower() or "mock" in results[0]

    def test_cuda_mock(self):
        model = InCoderModel(mock=True)
        results = model.generate("Write a CUDA kernel")
        assert "CUDA" in results[0] or "cuda" in results[0].lower() or "mock" in results[0]

    def test_multiple_sequences(self):
        model = InCoderModel(mock=True)
        config = GenerationConfig(num_return_sequences=3)
        results = model.generate("test", config)
        assert len(results) == 3


class TestGenerationConfig:
    def test_defaults(self):
        config = GenerationConfig()
        assert config.max_new_tokens == 512
        assert config.temperature == 0.2
        assert config.num_return_sequences == 1
