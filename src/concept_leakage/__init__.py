"""concept_leakage: measuring concept leakage in concept bottleneck models.

Reimplementation and extension of the leakage measure of Makonnen, Vandenhirtz,
Laguna and Vogt (2025), "Measuring Leakage in Concept-Based Methods: An
Information Theoretic Approach", arXiv:2504.09459.
"""

from .calibration import fit_temperature, mean_nll, per_sample_nll
from .estimator import PRESETS, JudgeConfig, LeakageResult, estimate_leakage

__version__ = "0.1.0"

__all__ = [
    "estimate_leakage",
    "JudgeConfig",
    "LeakageResult",
    "PRESETS",
    "fit_temperature",
    "mean_nll",
    "per_sample_nll",
    "__version__",
]
