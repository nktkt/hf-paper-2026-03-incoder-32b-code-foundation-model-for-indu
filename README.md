# InCoder-32B: Code Foundation Model for Industrial Scenarios

Inference and evaluation framework for **InCoder-32B** ([arXiv 2603.16790](https://arxiv.org/abs/2603.16790)), a 32B-parameter dense code foundation model unifying code intelligence across chip design, GPU kernel optimization, embedded systems, compiler optimization, and 3D modeling.

> **Disclaimer**: This is an unofficial implementation of the inference/evaluation tooling. The model weights are available at [HuggingFace](https://huggingface.co/Multilingual-Multimodal-NLP/IndustrialCoder). We do not reproduce the training pipeline (requires 4096 GPUs).

## What This Project Implements

- **Model inference wrapper** with FIM (Fill-in-the-Middle) support for code completion and infilling
- **Industrial prompt templates** for all 4 domains: chip design (Verilog), GPU optimization (CUDA/Triton), embedded systems (ARM C), 3D CAD (CadQuery)
- **Task normalization** implementing the paper's 5-component format (description, interface, platform, dependencies, verification)
- **All evaluation metrics** from the paper:
  - VeriScope scoring (0/50/100)
  - Syn@k / Func@k for hardware verification
  - Pass@k for code generation
  - fast_p for GPU kernel benchmarks
  - Fix rate for code repair
  - Volumetric IoU for 3D CAD
  - ArchXBench (n, t) scoring
- **Execution verification framework** for Verilog, Python, and C code
- **Domain utilities**: Verilog syntax validation, CUDA kernel extraction, embedded peripheral detection, CadQuery validation
- **Code repair prompting** with error feedback

## What Is Intentionally Omitted

- Model training (3-stage pipeline requires 4096 GPUs)
- Training data pipeline (proprietary industrial data)
- Full benchmark datasets (VeriScope, KernelBench, etc.)
- Model weights (download from HuggingFace)

## Project Structure

```
src/incoder/
  model.py              Model wrapper, FIM, generation config
  prompts.py            Domain-specific prompt templates (4 domains + repair)
  task.py               5-component task normalization
  metrics.py            All evaluation metrics (9 functions)
  verification.py       Execution verification (Verilog, Python, C)
  domains/
    chip_design.py      Verilog utilities, testbench generation
    gpu_optim.py        CUDA/Triton utilities, benchmarking
    embedded.py         ARM embedded C validation, peripheral detection
    cad.py              CadQuery validation and testing

tests/                  64 tests across 5 test modules
examples/               Demo scripts for chip design and GPU optimization
```

## Requirements

- Python >= 3.10
- For model inference: `torch>=2.0`, `transformers>=4.40` (+ GPU with ~64GB+ VRAM)
- For verification: domain tools (`iverilog`, `nvcc`, `gcc`, `cadquery`)

## Installation

```bash
python -m venv .venv && source .venv/bin/activate

# Core (no model dependencies)
pip install -e .

# With model support
pip install -e ".[model]"

# Development
pip install -e ".[dev]"
```

## Usage

### Mock mode (no GPU needed)

```python
from incoder import InCoderModel

model = InCoderModel(mock=True)
result = model.generate("module adder(input a, b, output sum);")
print(result[0])
```

### With real model

```python
from incoder import InCoderModel
from incoder.prompts import format_chip_design_prompt

model = InCoderModel("Multilingual-Multimodal-NLP/IndustrialCoder")
prompt = format_chip_design_prompt(
    "Design a 4-bit ripple carry adder",
    "module adder4(input [3:0] a, b, input cin, output [3:0] sum, output cout);"
)
results = model.generate(prompt)
```

### Fill-in-the-Middle

```python
model = InCoderModel(mock=True)
results = model.complete_fim(
    prefix="module counter(\n  input clk,\n  output reg [7:0] count\n);\n",
    suffix="\nendmodule"
)
```

### Evaluation metrics

```python
from incoder.metrics import veriscope_score, pass_at_k, fast_p

score = veriscope_score(compiles=True, tests_pass=True)  # 100
pk = pass_at_k(n=10, c=3, k=1)  # ~0.3
fp = fast_p([True, True, False], [1.5, 0.8, 2.0], p=1.0)  # 0.33
```

## Testing

```bash
pytest tests/ -v
```

## Limitations

1. **No training**: Cannot reproduce the 3-stage training pipeline
2. **Mock-only testing**: Model inference tested with mock backend
3. **External tools required**: Verilog simulation, CUDA compilation need local installation
4. **Model size**: 32B parameters requires significant GPU memory

## Future Work

- Streaming generation support
- Batch evaluation across full benchmarks
- vLLM/SGLang backend integration
- Industrial simulation environment Docker images
- Benchmark dataset loaders

## Citation

```bibtex
@article{zhang2026incoder,
  title={InCoder-32B: Code Foundation Model for Industrial Scenarios},
  author={Zhang, Wei and Wu, Jiajun and Cheng, Junhang and others},
  journal={arXiv preprint arXiv:2603.16790},
  year={2026}
}
```

## License

MIT
