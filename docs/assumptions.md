# InCoder-32B: Assumptions and Limitations

## Nature of This Implementation

InCoder-32B is a 32B-parameter code LLM. We cannot train it (requires 4096
GPUs). Instead, we implement the tooling, evaluation framework, and inference
pipeline described in the paper, targeting the publicly available model on
HuggingFace.

## Assumptions

1. **Model availability**: The model is at `Multilingual-Multimodal-NLP/IndustrialCoder`
   on HuggingFace. Users need their own access and GPU resources.

2. **FIM tokens**: We assume standard FIM format with `<fim_prefix>`,
   `<fim_suffix>`, `<fim_middle>` tokens, consistent with common code LLMs.

3. **Task normalization**: The paper's 5-component task format (description,
   interface constraints, target platform, dependencies, verification) is
   reconstructed from the paper's description.

4. **Evaluation metrics**: Implemented from the paper's descriptions. Exact
   thresholds and edge cases may differ from the authors' implementation.

5. **Domain-specific tools**: The paper uses Icarus Verilog, Verilator, Yosys,
   nvcc, CadQuery, Renode, etc. Our framework provides the interface but
   actual tool execution requires local installation.

## Limitations

1. **No model training**: Cannot reproduce the 3-stage training pipeline
2. **No proprietary data**: Industrial training data is not available
3. **Metric approximations**: Some metrics (FVMD, IoU) are simplified
4. **Tool dependencies**: Verilog simulation, CUDA compilation, etc. require
   external tools not bundled with this package
5. **Model size**: 32B parameters requires ~64GB+ GPU memory for inference

## What This IS / IS NOT

**IS**: A complete inference and evaluation framework for InCoder-32B and
similar industrial code LLMs, with domain-specific templates and metrics.

**IS NOT**: A training pipeline or reproduction of the model weights.
