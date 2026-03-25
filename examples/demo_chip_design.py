"""Demo: Chip design code generation with InCoder-32B."""

from incoder.metrics import veriscope_score
from incoder.model import InCoderModel
from incoder.prompts import format_chip_design_prompt
from incoder.task import create_chip_design_task


def main() -> None:
    model = InCoderModel(mock=True)
    print("InCoder-32B Chip Design Demo (mock mode)\n")

    # Create a task
    task = create_chip_design_task(
        description="Design a 4-bit binary adder with carry-in and carry-out",
        module_interface=(
            "module adder4(input [3:0] a, b, input cin, output [3:0] sum, output cout);"
        ),
        difficulty=2,
    )
    print(f"Task: {task.description}")
    print(f"Domain: {task.domain.value}")
    print(f"Platform: {task.platform}\n")

    # Generate code
    prompt = format_chip_design_prompt(task.description, task.interface)
    results = model.generate(prompt)
    generated = results[0]
    print(f"Generated code:\n{generated}\n")

    # Mock verification scores
    scores = [
        veriscope_score(True, True),
        veriscope_score(True, False),
        veriscope_score(False, False),
    ]
    print(f"VeriScope scores for 3 candidates: {scores}")
    print(f"Average: {sum(scores) / len(scores):.1f}")


if __name__ == "__main__":
    main()
