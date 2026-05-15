# Q-Res: Quantile-Based Residual Regularization for VLA

__version__ = "0.1.0"
__author__ = "Lexus-X Research"

from .core import QResWrapper
from .losses import QuantileCrossingLoss
from .utils import compute_quantiles, enforce_monotonicity

__all__ = [
    "QResWrapper",
    "QuantileCrossingLoss",
    "compute_quantiles",
    "enforce_monotonicity",
]
