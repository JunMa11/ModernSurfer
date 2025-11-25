"""
ModernSurfer: Fast and accurate brain MRI segmentation based on nnU-Net
"""

__version__ = "0.1.0"
__author__ = "Jun Ma"

from .inference import run_inference
from .predictor import SimplePredictor

__all__ = ["run_inference", "SimplePredictor"]
