"""
Line Detection using HoughLinesP with Zhang-Suen Thinning
==========================================================
Detects piping lines and connections in P&ID diagrams.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
import cv2


@dataclass
class BoundingBox:
    """Pixel-based bounding box for masking."""
    topX: float
    topY: float
    bottomX: float
    bottomY: float


@dataclass
class LineSegment:
    """A detected line segment with normalized [0,1] coordinates."""
    startX: float
    startY: float
    endX: float
    endY: float
    
    @property
    def length(self) -> float:
        return ((self.endX - self.startX)**2 + (self.endY - self.startY)**2)**0.5
    
    @property
    def is_horizontal(self) -> bool:
        dx = abs(self.endX - self.startX)
        dy = abs(self.endY - self.startY)
        return dx > dy
    
    @property
    def is_vertical(self) -> bool:
        return not self.is_horizontal
    
    @property
    def angle(self) -> float:
        """Angle in degrees from horizontal."""
        import math
        dx = self.endX - self.startX
        dy = self.endY - self.startY
        return math.degrees(math.atan2(dy, dx))
    
    @property
    def center(self) -> Tuple[float, float]:
        return (
            (self.startX + self.endX) / 2,
            (self.startY + self.endY) / 2
        )
    
    def to_dict(self) -> dict:
        return {
            "startX": self.startX,
            "startY": self.startY,
            "endX": self.endX,
            "endY": self.endY
        }


@dataclass
class LineDetectionResult:
    """Result from line detection."""
    line_segments: List[LineSegment] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0
    inference_time: float = 0.0
    
    @property
    def count(self) -> int:
        return len(self.line_segments)
    
    @property
    def horizontal_lines(self) -> List[LineSegment]:
        return [l for l in self.line_segments if l.is_horizontal]
    
    @property
    def vertical_lines(self) -> List[LineSegment]:
        return [l for l in self.line_segments if l.is_vertical]


class HoughLineDetector:
    """Low-level HoughLinesP detector."""
    
    DEFAULT_RHO = 1
    DEFAULT_THETA_DIVISOR = 180
    DEFAULT_THRESHOLD = 80
    DEFAULT_MAX_GAP = 15
    DEFAULT_MIN_LENGTH = 50
    
    def __init__(self,
                 rho: float = None,
                 theta_divisor: float = None,
                 threshold: int = None,
                 max_line_gap: int = None,
                 min_line_length: int = None):
        self.rho = rho or self.DEFAULT_RHO
        self.theta_divisor = theta_divisor or self.DEFAULT_THETA_DIVISOR
        self.threshold = threshold or self.DEFAULT_THRESHOLD
        self.max_line_gap = max_line_gap or self.DEFAULT_MAX_GAP
        self.min_line_length = min_line_length or self.DEFAULT_MIN_LENGTH
    
    def detect(self, binary_image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect lines in a binary image."""
        theta = np.pi / self.theta_divisor
        
        lines = cv2.HoughLinesP(
            binary_image,
            rho=self.rho,
            theta=theta,
            threshold=self.threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap
        )
        
        if lines is None:
            return []
        
        return [(l[0][0], l[0][1], l[0][2], l[0][3]) for l in lines]


class LineDetector:
    """
    Line detector for P&ID diagrams.
    
    Uses HoughLinesP with optional Zhang-Suen thinning for accurate
    detection of piping lines while avoiding symbols and text.
    """
    
    def __init__(self,
                 enable_thinning: bool = True,
                 enable_morphology: bool = False,
                 threshold: int = 50,
                 min_line_length: int = 30,
                 max_line_gap: int = 10,
                 box_padding: int = 3):
        """
        Initialize the line detector.
        
        Args:
            enable_thinning: Apply Zhang-Suen thinning
            enable_morphology: Apply morphological cleanup
            threshold: HoughLinesP accumulator threshold
            min_line_length: Minimum line length in pixels
            max_line_gap: Maximum gap to merge segments
            box_padding: Padding when masking bounding boxes
        """
        self.enable_thinning = enable_thinning
        self.enable_morphology = enable_morphology
        self.box_padding = box_padding
        
        self.hough_detector = HoughLineDetector(
            threshold=threshold,
            min_line_length=min_line_length,
            max_line_gap=max_line_gap
        )
        
        # Check for thinning support
        self._thinning_available = hasattr(cv2, 'ximgproc')
    
    def _mask_boxes(self,
                    binary: np.ndarray,
                    boxes: List[BoundingBox]) -> np.ndarray:
        """Mask out bounding box regions."""
        result = binary.copy()
        pad = self.box_padding
        
        for box in boxes:
            x1 = max(0, int(box.topX) - pad)
            y1 = max(0, int(box.topY) - pad)
            x2 = min(binary.shape[1], int(box.bottomX) + pad)
            y2 = min(binary.shape[0], int(box.bottomY) + pad)
            result[y1:y2, x1:x2] = 0
        
        return result
    
    def _apply_thinning(self, binary: np.ndarray) -> np.ndarray:
        """Apply Zhang-Suen thinning."""
        if not self._thinning_available:
            return binary
        return cv2.ximgproc.thinning(binary, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    
    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """Convert image to binary for line detection."""
        # Grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Binary threshold (invert for dark lines on light background)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Optional morphology
        if self.enable_morphology:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return binary
    
    def detect(self,
               image: np.ndarray,
               symbol_boxes: List[BoundingBox] = None,
               text_boxes: List[BoundingBox] = None) -> LineDetectionResult:
        """
        Detect lines in a P&ID image.
        
        Args:
            image: BGR image as numpy array
            symbol_boxes: Bounding boxes of symbols to mask (pixel coords)
            text_boxes: Bounding boxes of text to mask (pixel coords)
            
        Returns:
            LineDetectionResult with detected line segments
        """
        import time
        
        h, w = image.shape[:2]
        start = time.perf_counter()
        
        # Preprocess
        binary = self._preprocess(image)
        
        # Mask symbols and text
        all_boxes = []
        if symbol_boxes:
            all_boxes.extend(symbol_boxes)
        if text_boxes:
            all_boxes.extend(text_boxes)
        
        if all_boxes:
            binary = self._mask_boxes(binary, all_boxes)
        
        # Apply thinning
        if self.enable_thinning and self._thinning_available:
            binary = self._apply_thinning(binary)
        
        # Detect lines
        raw_lines = self.hough_detector.detect(binary)
        
        # Convert to normalized LineSegments
        segments = []
        for x1, y1, x2, y2 in raw_lines:
            segments.append(LineSegment(
                startX=x1 / w,
                startY=y1 / h,
                endX=x2 / w,
                endY=y2 / h
            ))
        
        inference_time = time.perf_counter() - start
        
        return LineDetectionResult(
            line_segments=segments,
            image_width=w,
            image_height=h,
            inference_time=inference_time
        )
    
    def detect_from_path(self,
                         image_path: str,
                         symbol_boxes: List[BoundingBox] = None,
                         text_boxes: List[BoundingBox] = None) -> LineDetectionResult:
        """
        Detect lines from an image file.
        
        Args:
            image_path: Path to the image file
            symbol_boxes: Bounding boxes of symbols (pixel coords)
            text_boxes: Bounding boxes of text (pixel coords)
            
        Returns:
            LineDetectionResult with detected line segments
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        return self.detect(image, symbol_boxes, text_boxes)
