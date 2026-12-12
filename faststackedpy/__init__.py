"""Native corrective-weighted stacked DiD; no cross-language runtime."""
__version__ = '0.1.0'
from .core import fit, StackedError
from .prepared import prepare_estimator

__all__ = ["fit", "StackedError", "prepare_estimator"]
