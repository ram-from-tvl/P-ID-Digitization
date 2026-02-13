"""
P&ID Digitization - Configuration Settings
==========================================
All configurable parameters for the pipeline.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import os


@dataclass
class YOLOConfig:
    """Symbol detection (YOLO) configuration."""
    model_path: str = "models/yolo/best.pt"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    device: str = "cpu"  # or "cuda"


@dataclass
class OCRConfig:
    """Text detection (EasyOCR) configuration."""
    languages: List[str] = field(default_factory=lambda: ["en"])
    gpu: bool = False
    confidence_threshold: float = 0.3
    paragraph: bool = False


@dataclass
class LineDetectionConfig:
    """Line detection (HoughLinesP) configuration."""
    enable_thinning: bool = True
    enable_morphology: bool = False
    rho: float = 1.0
    theta_divisor: float = 180.0
    threshold: int = 50
    min_line_length: int = 30
    max_line_gap: int = 10
    box_padding: int = 3


@dataclass
class ArrowDetectionConfig:
    """Arrow direction detection configuration."""
    method: str = "template_matching"  # or "contour", "gradient", "hybrid"
    template_threshold: float = 0.6
    angle_tolerance: float = 45.0


@dataclass
class GraphConfig:
    """Graph construction configuration."""
    # Distance thresholds (normalized 0-1)
    line_segment_padding: float = 0.008
    line_buffer: float = 0.012
    distance_threshold_symbols: float = 0.025
    distance_threshold_text: float = 0.02
    distance_threshold_lines: float = 0.03
    symbol_to_symbol_distance: float = 0.04
    
    # Labels
    arrow_labels: List[str] = field(default_factory=lambda: ["Arrow", "24"])
    asset_prefixes: List[str] = field(default_factory=lambda: [
        "Equipment/",
        "Instrument/Indicator/",
        "Instrument/Valve/"
    ])
    connectable_prefixes: List[str] = field(default_factory=lambda: [
        "Instrument/Valve/",
        "Piping/Fittings/"
    ])


@dataclass
class Neo4jConfig:
    """Neo4j database configuration."""
    enabled: bool = True
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = "pidpassword123"
    database: str = "neo4j"


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""
    yolo: YOLOConfig = field(default_factory=YOLOConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    line_detection: LineDetectionConfig = field(default_factory=LineDetectionConfig)
    arrow_detection: ArrowDetectionConfig = field(default_factory=ArrowDetectionConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig)
    
    # Output settings
    output_dir: str = "output"
    save_visualizations: bool = True
    save_json: bool = True
    verbose: bool = True
    
    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Create config from environment variables."""
        config = cls()
        
        # Neo4j from environment
        if os.getenv("NEO4J_URI"):
            config.neo4j.uri = os.getenv("NEO4J_URI")
        if os.getenv("NEO4J_USER"):
            config.neo4j.user = os.getenv("NEO4J_USER")
        if os.getenv("NEO4J_PASSWORD"):
            config.neo4j.password = os.getenv("NEO4J_PASSWORD")
        if os.getenv("NEO4J_ENABLED"):
            config.neo4j.enabled = os.getenv("NEO4J_ENABLED").lower() == "true"
        
        # YOLO model path
        if os.getenv("YOLO_MODEL_PATH"):
            config.yolo.model_path = os.getenv("YOLO_MODEL_PATH")
        
        return config


# YOLO class mapping (trained model)
YOLO_CLASS_NAMES = {
    0: "Equipment/Boiler",
    1: "Equipment/Compressor",
    2: "Equipment/Cooler",
    3: "Equipment/CoolingTower",
    4: "Equipment/Exchanger",
    5: "Equipment/Expander",
    6: "Equipment/Fan",
    7: "Equipment/Filter",
    8: "Equipment/Heater",
    9: "Equipment/Motor",
    10: "Equipment/Mixer",
    11: "Equipment/Pump",
    12: "Equipment/Reactor",
    13: "Equipment/Screen",
    14: "Equipment/Separator",
    15: "Equipment/Tank",
    16: "Equipment/Vessel",
    17: "Instrument/Indicator/Flow",
    18: "Instrument/Indicator/Level",
    19: "Instrument/Indicator/Pressure",
    20: "Instrument/Indicator/Temperature",
    21: "Instrument/Valve/Control",
    22: "Instrument/Valve/Gate",
    23: "Instrument/Valve/Globe",
    24: "Arrow",
    25: "Piping/Fittings/Elbow",
    26: "Piping/Fittings/Tee",
    27: "Piping/Fittings/Reducer",
    28: "Piping/Fittings/Cap",
    29: "Piping/Fittings/Flange",
    30: "Piping/Pipe",
    31: "Unknown",
}
