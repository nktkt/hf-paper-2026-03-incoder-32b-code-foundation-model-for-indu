"""InCoder-32B: Code Foundation Model for Industrial Scenarios.

Inference and evaluation framework for industrial code generation
across chip design, GPU optimization, embedded systems, and 3D modeling.
"""

from incoder.model import InCoderModel
from incoder.task import IndustrialTask

__all__ = ["InCoderModel", "IndustrialTask"]
