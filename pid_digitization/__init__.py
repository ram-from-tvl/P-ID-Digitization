"""
P&ID Digitization Package
=========================
Local P&ID digitization pipeline using YOLO, EasyOCR, and Neo4j.

Components:
    - Symbol Detection (YOLO11)
    - Text Detection (EasyOCR)
    - Line Detection (HoughLinesP + Zhang-Suen thinning)
    - Arrow Direction (Template Matching)
    - Graph Construction (NetworkX + Neo4j)
"""

__version__ = "1.0.0"
__author__ = "P&ID Digitization Team"

from .pipeline import PIDPipeline, PipelineResult
from .config.settings import PipelineConfig

__all__ = ["PIDPipeline", "PipelineResult", "PipelineConfig"]
