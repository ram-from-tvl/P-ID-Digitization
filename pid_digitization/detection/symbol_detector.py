"""
Symbol Detection using YOLO11
==============================
Detects equipment, instruments, valves, and other P&ID symbols.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


@dataclass
class BoundingBox:
    """Normalized bounding box [0-1]."""
    topX: float
    topY: float
    bottomX: float
    bottomY: float
    
    @property
    def width(self) -> float:
        return self.bottomX - self.topX
    
    @property
    def height(self) -> float:
        return self.bottomY - self.topY
    
    @property
    def center(self) -> Tuple[float, float]:
        return (
            (self.topX + self.bottomX) / 2,
            (self.topY + self.bottomY) / 2
        )
    
    @property
    def area(self) -> float:
        return self.width * self.height
    
    def to_pixels(self, width: int, height: int) -> Tuple[int, int, int, int]:
        """Convert to pixel coordinates (x1, y1, x2, y2)."""
        return (
            int(self.topX * width),
            int(self.topY * height),
            int(self.bottomX * width),
            int(self.bottomY * height)
        )
    
    def to_dict(self) -> dict:
        return {
            "topX": self.topX,
            "topY": self.topY,
            "bottomX": self.bottomX,
            "bottomY": self.bottomY
        }


@dataclass
class Symbol:
    """Detected symbol with label, confidence, and bounding box."""
    id: int
    label: str
    score: float
    bbox: BoundingBox
    text_associated: Optional[str] = None
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "score": self.score,
            "bbox": self.bbox.to_dict(),
            "text_associated": self.text_associated
        }


@dataclass
class SymbolDetectionResult:
    """Result from symbol detection."""
    symbols: List[Symbol] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0
    inference_time: float = 0.0
    
    @property
    def count(self) -> int:
        return len(self.symbols)
    
    def get_by_label(self, label_prefix: str) -> List[Symbol]:
        """Get symbols matching label prefix."""
        return [s for s in self.symbols if s.label.startswith(label_prefix)]
    
    def get_arrows(self) -> List[Symbol]:
        """Get arrow symbols."""
        return [s for s in self.symbols if s.label in ["Arrow", "24"]]


# YOLO class mapping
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


class SymbolDetector:
    """
    YOLO-based symbol detector for P&ID diagrams.
    
    Detects equipment, instruments, valves, pipes, and flow arrows.
    """
    
    def __init__(self, 
                 model_path: str = "models/yolo/best.pt",
                 confidence: float = 0.25,
                 iou_threshold: float = 0.45,
                 device: str = "cpu"):
        """
        Initialize the symbol detector.
        
        Args:
            model_path: Path to YOLO model weights
            confidence: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            device: Device to run inference on ('cpu' or 'cuda')
        """
        if not YOLO_AVAILABLE:
            raise ImportError("ultralytics package not installed. "
                            "Install with: pip install ultralytics")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = device
        self.class_names = YOLO_CLASS_NAMES
    
    def detect(self, 
               image_path: str,
               confidence: float = None) -> SymbolDetectionResult:
        """
        Detect symbols in a P&ID image.
        
        Args:
            image_path: Path to the image file
            confidence: Override confidence threshold
            
        Returns:
            SymbolDetectionResult with detected symbols
        """
        import time
        import cv2
        
        conf = confidence or self.confidence
        
        # Load image for dimensions
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        h, w = image.shape[:2]
        
        # Run inference
        start = time.perf_counter()
        results = self.model(
            image_path,
            conf=conf,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )
        inference_time = time.perf_counter() - start
        
        # Parse results
        symbols = []
        for result in results:
            for i, box in enumerate(result.boxes):
                cls_id = int(box.cls[0].cpu().numpy())
                conf_score = float(box.conf[0].cpu().numpy())
                xyxy = box.xyxy[0].cpu().numpy()
                
                # Normalize coordinates
                bbox = BoundingBox(
                    topX=float(xyxy[0]) / w,
                    topY=float(xyxy[1]) / h,
                    bottomX=float(xyxy[2]) / w,
                    bottomY=float(xyxy[3]) / h
                )
                
                label = self.class_names.get(cls_id, f"Class_{cls_id}")
                
                symbols.append(Symbol(
                    id=len(symbols),
                    label=label,
                    score=conf_score,
                    bbox=bbox
                ))
        
        return SymbolDetectionResult(
            symbols=symbols,
            image_width=w,
            image_height=h,
            inference_time=inference_time
        )
    
    def detect_from_array(self,
                          image: np.ndarray,
                          confidence: float = None) -> SymbolDetectionResult:
        """
        Detect symbols from a numpy array.
        
        Args:
            image: BGR image as numpy array
            confidence: Override confidence threshold
            
        Returns:
            SymbolDetectionResult with detected symbols
        """
        import time
        
        conf = confidence or self.confidence
        h, w = image.shape[:2]
        
        start = time.perf_counter()
        results = self.model(
            image,
            conf=conf,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )
        inference_time = time.perf_counter() - start
        
        symbols = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0].cpu().numpy())
                conf_score = float(box.conf[0].cpu().numpy())
                xyxy = box.xyxy[0].cpu().numpy()
                
                bbox = BoundingBox(
                    topX=float(xyxy[0]) / w,
                    topY=float(xyxy[1]) / h,
                    bottomX=float(xyxy[2]) / w,
                    bottomY=float(xyxy[3]) / h
                )
                
                label = self.class_names.get(cls_id, f"Class_{cls_id}")
                
                symbols.append(Symbol(
                    id=len(symbols),
                    label=label,
                    score=conf_score,
                    bbox=bbox
                ))
        
        return SymbolDetectionResult(
            symbols=symbols,
            image_width=w,
            image_height=h,
            inference_time=inference_time
        )
