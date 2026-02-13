"""
Text Detection using EasyOCR
=============================
Detects and extracts text from P&ID diagrams.
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
import cv2

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False


@dataclass
class BoundingBox:
    """Normalized bounding box [0-1]."""
    topX: float
    topY: float
    bottomX: float
    bottomY: float
    
    @property
    def center(self) -> Tuple[float, float]:
        return (
            (self.topX + self.bottomX) / 2,
            (self.topY + self.bottomY) / 2
        )
    
    def to_pixels(self, width: int, height: int) -> Tuple[int, int, int, int]:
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
class TextRegion:
    """Detected text region with content and bounding box."""
    id: int
    text: str
    bbox: BoundingBox
    confidence: float = 1.0
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "confidence": self.confidence,
            "bbox": self.bbox.to_dict()
        }


@dataclass
class TextDetectionResult:
    """Result from text detection."""
    regions: List[TextRegion] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0
    inference_time: float = 0.0
    
    @property
    def count(self) -> int:
        return len(self.regions)
    
    def get_text_near(self, 
                      bbox: BoundingBox, 
                      max_distance: float = 0.05) -> Optional[str]:
        """Find text closest to a bounding box."""
        best_text = None
        best_dist = float('inf')
        
        cx, cy = bbox.center
        
        for region in self.regions:
            rx, ry = region.bbox.center
            dist = ((cx - rx)**2 + (cy - ry)**2)**0.5
            
            if dist < best_dist and dist < max_distance:
                best_text = region.text
                best_dist = dist
        
        return best_text


class ImagePreprocessor:
    """Preprocess images for better OCR accuracy."""
    
    @staticmethod
    def enhance(image: np.ndarray) -> np.ndarray:
        """Apply enhancement for P&ID text."""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Denoise
        denoised = cv2.fastNlMeansDenoising(gray, h=10)
        
        # Adaptive threshold for line drawings
        binary = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )
        
        # Convert back to BGR for EasyOCR
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    
    @staticmethod
    def sharpen(image: np.ndarray) -> np.ndarray:
        """Sharpen image for clearer text."""
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        return cv2.filter2D(image, -1, kernel)


class TextDetector:
    """
    EasyOCR-based text detector for P&ID diagrams.
    
    Extracts equipment tags, instrument labels, and other text.
    """
    
    def __init__(self,
                 languages: List[str] = None,
                 gpu: bool = False,
                 confidence_threshold: float = 0.3,
                 preprocess: bool = False):
        """
        Initialize the text detector.
        
        Args:
            languages: OCR languages (default: ['en'])
            gpu: Use GPU acceleration
            confidence_threshold: Minimum confidence for text
            preprocess: Apply image preprocessing
        """
        if not EASYOCR_AVAILABLE:
            raise ImportError("easyocr package not installed. "
                            "Install with: pip install easyocr")
        
        self.languages = languages or ["en"]
        self.confidence_threshold = confidence_threshold
        self.preprocess = preprocess
        
        # Initialize reader (lazy load to save memory)
        self._reader = None
        self._gpu = gpu
    
    @property
    def reader(self):
        """Lazy-load the EasyOCR reader."""
        if self._reader is None:
            self._reader = easyocr.Reader(
                self.languages,
                gpu=self._gpu,
                verbose=False
            )
        return self._reader
    
    def detect(self,
               image_path: str,
               confidence: float = None) -> TextDetectionResult:
        """
        Detect text in a P&ID image.
        
        Args:
            image_path: Path to the image file
            confidence: Override confidence threshold
            
        Returns:
            TextDetectionResult with detected text regions
        """
        import time
        
        conf_threshold = confidence or self.confidence_threshold
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        h, w = image.shape[:2]
        
        # Preprocess if enabled
        if self.preprocess:
            image = ImagePreprocessor.enhance(image)
        
        # Run OCR
        start = time.perf_counter()
        results = self.reader.readtext(image)
        inference_time = time.perf_counter() - start
        
        # Parse results
        regions = []
        for i, (bbox_pts, text, conf) in enumerate(results):
            if conf < conf_threshold:
                continue
            
            # EasyOCR returns 4 corner points
            xs = [p[0] for p in bbox_pts]
            ys = [p[1] for p in bbox_pts]
            
            regions.append(TextRegion(
                id=len(regions),
                text=text,
                bbox=BoundingBox(
                    topX=min(xs) / w,
                    topY=min(ys) / h,
                    bottomX=max(xs) / w,
                    bottomY=max(ys) / h
                ),
                confidence=conf
            ))
        
        return TextDetectionResult(
            regions=regions,
            image_width=w,
            image_height=h,
            inference_time=inference_time
        )
    
    def detect_from_array(self,
                          image: np.ndarray,
                          confidence: float = None) -> TextDetectionResult:
        """
        Detect text from a numpy array.
        
        Args:
            image: BGR image as numpy array
            confidence: Override confidence threshold
            
        Returns:
            TextDetectionResult with detected text regions
        """
        import time
        
        conf_threshold = confidence or self.confidence_threshold
        h, w = image.shape[:2]
        
        # Preprocess if enabled
        if self.preprocess:
            image = ImagePreprocessor.enhance(image)
        
        start = time.perf_counter()
        results = self.reader.readtext(image)
        inference_time = time.perf_counter() - start
        
        regions = []
        for i, (bbox_pts, text, conf) in enumerate(results):
            if conf < conf_threshold:
                continue
            
            xs = [p[0] for p in bbox_pts]
            ys = [p[1] for p in bbox_pts]
            
            regions.append(TextRegion(
                id=len(regions),
                text=text,
                bbox=BoundingBox(
                    topX=min(xs) / w,
                    topY=min(ys) / h,
                    bottomX=max(xs) / w,
                    bottomY=max(ys) / h
                ),
                confidence=conf
            ))
        
        return TextDetectionResult(
            regions=regions,
            image_width=w,
            image_height=h,
            inference_time=inference_time
        )
