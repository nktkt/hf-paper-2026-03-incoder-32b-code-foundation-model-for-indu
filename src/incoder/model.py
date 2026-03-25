"""Model loading and inference wrapper with FIM support.

Supports InCoder-32B and any HuggingFace causal language model.
Includes Fill-in-the-Middle (FIM) completion for code infilling.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GenerationConfig:
    """Configuration for text generation."""

    max_new_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.95
    top_k: int = 50
    do_sample: bool = True
    num_return_sequences: int = 1
    stop_tokens: list[str] = field(default_factory=lambda: ["\n```", "\nclass ", "\ndef "])


# Standard FIM special tokens
FIM_PREFIX = "<fim_prefix>"
FIM_SUFFIX = "<fim_suffix>"
FIM_MIDDLE = "<fim_middle>"


def format_fim_prompt(prefix: str, suffix: str) -> str:
    """Format a Fill-in-the-Middle prompt.

    FIM allows the model to complete code given surrounding context.
    Format: <fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>

    Args:
        prefix: Code before the cursor
        suffix: Code after the cursor

    Returns:
        FIM-formatted prompt string
    """
    return f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"


def format_completion_prompt(code_context: str, instruction: str = "") -> str:
    """Format a standard code completion prompt.

    Args:
        code_context: Existing code context
        instruction: Optional natural language instruction

    Returns:
        Formatted prompt
    """
    if instruction:
        return f"### Instruction:\n{instruction}\n\n### Code:\n{code_context}"
    return code_context


class InCoderModel:
    """Wrapper for InCoder-32B and compatible HuggingFace models.

    Provides a unified interface for:
    - Standard code completion
    - Fill-in-the-Middle (FIM) completion
    - Industrial code generation with domain-specific prompts

    Usage:
        # With real model (requires GPU + transformers)
        model = InCoderModel("Multilingual-Multimodal-NLP/IndustrialCoder")

        # Mock mode for testing
        model = InCoderModel(mock=True)
        result = model.generate("def hello():")
    """

    DEFAULT_MODEL_ID = "Multilingual-Multimodal-NLP/IndustrialCoder"

    def __init__(
        self,
        model_id: str | None = None,
        mock: bool = False,
        device: str = "auto",
    ) -> None:
        self.model_id = model_id or self.DEFAULT_MODEL_ID
        self.mock = mock
        self.device = device
        self._model = None
        self._tokenizer = None

        if not mock:
            self._load_model()

    def _load_model(self) -> None:
        """Load model and tokenizer from HuggingFace."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id, device_map=self.device, trust_remote_code=True
            )
        except ImportError:
            raise ImportError(
                "transformers package required. Install with: pip install transformers torch"
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model '{self.model_id}': {e}. "
                "Use mock=True for testing without the model."
            )

    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
    ) -> list[str]:
        """Generate code completions.

        Args:
            prompt: Input prompt (can be FIM-formatted)
            config: Generation configuration

        Returns:
            List of generated text strings
        """
        if config is None:
            config = GenerationConfig()

        if self.mock:
            return [self._mock_generate(prompt)] * config.num_return_sequences

        assert self._model is not None and self._tokenizer is not None

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        outputs = self._model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            do_sample=config.do_sample,
            num_return_sequences=config.num_return_sequences,
        )

        results = []
        for output in outputs:
            new_tokens = output[inputs["input_ids"].shape[1]:]
            text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
            results.append(text)
        return results

    def complete_fim(
        self,
        prefix: str,
        suffix: str,
        config: GenerationConfig | None = None,
    ) -> list[str]:
        """Fill-in-the-Middle code completion.

        Args:
            prefix: Code before the hole
            suffix: Code after the hole
            config: Generation configuration

        Returns:
            List of infill completions
        """
        prompt = format_fim_prompt(prefix, suffix)
        return self.generate(prompt, config)

    @staticmethod
    def _mock_generate(prompt: str) -> str:
        """Generate mock output for testing."""
        if FIM_MIDDLE in prompt:
            return "    # mock FIM completion\n    pass"
        if "verilog" in prompt.lower() or "module" in prompt.lower():
            return "// mock Verilog output\nassign out = in_a & in_b;"
        if "cuda" in prompt.lower() or "kernel" in prompt.lower():
            return "// mock CUDA kernel\n__global__ void kernel() {}"
        if "cadquery" in prompt.lower() or "cad" in prompt.lower():
            return "# mock CadQuery\nresult = cq.Workplane('XY').box(1, 1, 1)"
        return "# mock completion\npass"
