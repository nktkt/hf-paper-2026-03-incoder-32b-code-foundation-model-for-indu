"""Demo: GPU kernel optimization with InCoder-32B."""

from incoder.metrics import fast_p
from incoder.model import InCoderModel
from incoder.prompts import format_gpu_prompt
from incoder.task import create_gpu_optimization_task


def main() -> None:
    model = InCoderModel(mock=True)
    print("InCoder-32B GPU Optimization Demo (mock mode)\n")

    task = create_gpu_optimization_task(
        description="Implement an optimized matrix multiplication kernel",
        kernel_signature="__global__ void matmul(float *A, float *B, float *C, int N)",
        difficulty=3,
    )
    print(f"Task: {task.description}")
    print(f"Domain: {task.domain.value}\n")

    prompt = format_gpu_prompt(task.description, task.interface, "CUDA")
    results = model.generate(prompt)
    print(f"Generated kernel:\n{results[0]}\n")

    # Mock benchmark results
    correct = [True, True, False, True]
    speedups = [1.5, 0.8, 0.0, 2.1]
    print(f"fast_1.0: {fast_p(correct, speedups, 1.0):.2%}")
    print(f"fast_0.5: {fast_p(correct, speedups, 0.5):.2%}")


if __name__ == "__main__":
    main()
