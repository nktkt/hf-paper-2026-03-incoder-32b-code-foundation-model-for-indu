# InCoder-32B: Implementation Plan

## Summary

InCoder-32B (Industrial-Coder-32B) is a 32B-parameter dense decoder-only
code foundation model trained for industrial coding scenarios: chip design
(Verilog/SystemVerilog), GPU kernel optimization (CUDA/Triton), embedded
systems (C for ARM), compiler optimization (x86-64 assembly), and 3D
modeling (CadQuery/CAD).

Training pipeline: pre-training + industrial code annealing + progressive
context extension (8K->128K) with synthetic industrial data + execution-
grounded post-training with 2.5M verified samples.

The model is publicly available at:
- HuggingFace: Multilingual-Multimodal-NLP/IndustrialCoder
- GitHub: CSJianYang/Industrial-Coder

## MVP Scope

Since we cannot train a 32B model, the MVP implements tooling around it:

### Included

1. **Model inference wrapper** - Load InCoder-32B (or any HF causal LM)
   with configurable generation parameters, FIM support
2. **Industrial prompt templates** - Structured templates for all 4 domains:
   chip design, GPU optimization, embedded systems, 3D modeling
3. **Fill-in-the-Middle (FIM)** - FIM token handling for code completion
4. **Evaluation metrics** - All metrics from the paper:
   - VeriScope scoring (0/50/100)
   - Syn@k / Func@k for hardware verification
   - fast_p for GPU kernel benchmarks
   - IoU for 3D CAD evaluation
   - Pass@k for general code generation
   - Fix rate for code repair
5. **Execution verification framework** - Structure for running generated
   code against test suites (Verilog simulation, CUDA compilation, etc.)
6. **Task normalization** - The paper's 5-component task format
7. **Demo scripts** - Examples for each industrial domain
8. **Tests** for all components

### Intentionally Omitted

- Model training (requires 4096 GPUs)
- Training data pipeline (proprietary industrial data)
- Full benchmark evaluation (requires industrial simulation tools)
- Model weights download (user must have HF access)
- Agent trajectory generation

## Architecture

```
src/incoder/
  model.py          - Model loading, generation, FIM support
  prompts.py        - Industrial prompt templates (4 domains)
  task.py           - Task normalization (5-component format)
  metrics.py        - All evaluation metrics from the paper
  verification.py   - Execution verification framework
  domains/
    chip_design.py  - Verilog/SystemVerilog utilities
    gpu_optim.py    - CUDA/Triton utilities
    embedded.py     - Embedded C utilities
    cad.py          - CadQuery/3D modeling utilities
```

## File Plan

```
src/incoder/
  __init__.py
  model.py            Model wrapper with FIM
  prompts.py          Domain-specific prompt templates
  task.py             Task normalization
  metrics.py          Evaluation metrics
  verification.py     Execution verification
  domains/__init__.py
  domains/chip_design.py
  domains/gpu_optim.py
  domains/embedded.py
  domains/cad.py

tests/
  test_prompts.py
  test_task.py
  test_metrics.py
  test_model.py
  test_domains.py

examples/
  demo_chip_design.py
  demo_gpu_optim.py

docs/ plan.md, assumptions.md, review.md
```

## Test Plan

1. Prompt templates: correct formatting for each domain
2. Task normalization: 5-component structure validation
3. Metrics: known inputs produce expected scores
4. FIM: correct token insertion
5. Model wrapper: mock-based generation test
6. Domain utilities: format validation

## Risks

- Model may not be downloadable without HF authentication
- Industrial simulation tools (Icarus Verilog, nvcc) not available locally
- Model size (32B) requires significant GPU memory

## Explicit Non-Goals

- Training InCoder-32B
- Downloading or distributing model weights
- Running full benchmark evaluations
- Industrial simulation environment setup
