"""
Arrow Direction Detection using Template Matching
===================================================
Detects flow direction of arrows in P&ID diagrams.
"""

import os
from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple, Optional
import numpy as np
import cv2


class ArrowDirection(Enum):
    """Cardinal arrow directions."""
    UP = "up"
    DOWN = "down"
    LEFT = "left"
    RIGHT = "right"
    UNKNOWN = "unknown"


@dataclass
class ArrowDetectionResult:
    """Result from arrow direction detection."""
    direction: ArrowDirection
    confidence: float
    angle: float = 0.0
    method: str = "template_matching"
    
    def to_dict(self) -> dict:
        return {
            "direction": self.direction.value,
            "confidence": self.confidence,
            "angle": self.angle,
            "method": self.method
        }


class ArrowTemplates:
    """Generate arrow templates for matching."""
    
    @staticmethod
    def create_arrow(size: int = 32, direction: str = "right") -> np.ndarray:
        """Create a simple arrow template."""
        template = np.zeros((size, size), dtype=np.uint8)
        
        cx, cy = size // 2, size // 2
        length = size // 3
        head_size = size // 4
        
        if direction == "right":
            # Shaft
            cv2.line(template, (cx - length, cy), (cx + length, cy), 255, 2)
            # Arrowhead
            cv2.line(template, (cx + length, cy), 
                    (cx + length - head_size, cy - head_size), 255, 2)
            cv2.line(template, (cx + length, cy),
                    (cx + length - head_size, cy + head_size), 255, 2)
        elif direction == "left":
            cv2.line(template, (cx - length, cy), (cx + length, cy), 255, 2)
            cv2.line(template, (cx - length, cy),
                    (cx - length + head_size, cy - head_size), 255, 2)
            cv2.line(template, (cx - length, cy),
                    (cx - length + head_size, cy + head_size), 255, 2)
        elif direction == "up":
            cv2.line(template, (cx, cy - length), (cx, cy + length), 255, 2)
            cv2.line(template, (cx, cy - length),
                    (cx - head_size, cy - length + head_size), 255, 2)
            cv2.line(template, (cx, cy - length),
                    (cx + head_size, cy - length + head_size), 255, 2)
        elif direction == "down":
            cv2.line(template, (cx, cy - length), (cx, cy + length), 255, 2)
            cv2.line(template, (cx, cy + length),
                    (cx - head_size, cy + length - head_size), 255, 2)
            cv2.line(template, (cx, cy + length),
                    (cx + head_size, cy + length - head_size), 255, 2)
        
        return template
    
    @staticmethod
    def create_all_templates(sizes: List[int] = None) -> dict:
        """Create templates for all directions at multiple sizes."""
        sizes = sizes or [24, 32, 48]
        templates = {}
        
        for direction in ["right", "left", "up", "down"]:
            templates[direction] = []
            for size in sizes:
                templates[direction].append(
                    ArrowTemplates.create_arrow(size, direction)
                )
        
        return templates


class ArrowDetector:
    """
    Arrow direction detector using template matching.
    
    Detects the flow direction of arrow symbols.
    """
    
    def __init__(self,
                 template_threshold: float = 0.5,
                 method: str = "template_matching"):
        """
        Initialize the arrow detector.
        
        Args:
            template_threshold: Minimum match score
            method: Detection method ('template_matching', 'contour', 'gradient')
        """
        self.template_threshold = template_threshold
        self.method = method
        
        # Pre-generate templates
        self.templates = ArrowTemplates.create_all_templates([20, 28, 36, 48])
    
    def detect(self, 
               arrow_crop: np.ndarray) -> ArrowDetectionResult:
        """
        Detect direction of an arrow from its cropped image.
        
        Args:
            arrow_crop: Cropped BGR image of the arrow
            
        Returns:
            ArrowDetectionResult with direction estimate
        """
        if self.method == "template_matching":
            return self._detect_template(arrow_crop)
        elif self.method == "contour":
            return self._detect_contour(arrow_crop)
        elif self.method == "gradient":
            return self._detect_gradient(arrow_crop)
        else:
            return self._detect_template(arrow_crop)
    
    def _detect_template(self, crop: np.ndarray) -> ArrowDetectionResult:
        """Detect using template matching."""
        # Convert to grayscale
        if len(crop.shape) == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop.copy()
        
        # Binary threshold
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        best_direction = ArrowDirection.UNKNOWN
        best_score = 0.0
        
        for direction, temps in self.templates.items():
            for template in temps:
                # Skip if template larger than image
                if template.shape[0] > binary.shape[0] or \
                   template.shape[1] > binary.shape[1]:
                    continue
                
                # Match template
                result = cv2.matchTemplate(binary, template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(result)
                
                if max_val > best_score:
                    best_score = max_val
                    best_direction = ArrowDirection(direction)
        
        if best_score < self.template_threshold:
            # Fallback to aspect ratio
            return self._detect_aspect_ratio(crop)
        
        return ArrowDetectionResult(
            direction=best_direction,
            confidence=best_score,
            method="template_matching"
        )
    
    def _detect_contour(self, crop: np.ndarray) -> ArrowDetectionResult:
        """Detect using contour analysis."""
        # Convert to grayscale
        if len(crop.shape) == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop.copy()
        
        # Binary
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return ArrowDetectionResult(
                direction=ArrowDirection.UNKNOWN,
                confidence=0.0,
                method="contour"
            )
        
        # Get largest contour
        largest = max(contours, key=cv2.contourArea)
        
        # Get centroid and extremes
        M = cv2.moments(largest)
        if M["m00"] == 0:
            return ArrowDetectionResult(
                direction=ArrowDirection.UNKNOWN,
                confidence=0.0,
                method="contour"
            )
        
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        
        # Find extreme points
        leftmost = tuple(largest[largest[:, :, 0].argmin()][0])
        rightmost = tuple(largest[largest[:, :, 0].argmax()][0])
        topmost = tuple(largest[largest[:, :, 1].argmin()][0])
        bottommost = tuple(largest[largest[:, :, 1].argmax()][0])
        
        h, w = crop.shape[:2]
        
        # Determine direction based on centroid offset from center
        dx = cx - w / 2
        dy = cy - h / 2
        
        if abs(dx) > abs(dy):
            direction = ArrowDirection.RIGHT if dx > 0 else ArrowDirection.LEFT
        else:
            direction = ArrowDirection.DOWN if dy > 0 else ArrowDirection.UP
        
        confidence = min(1.0, cv2.contourArea(largest) / (w * h) * 10)
        
        return ArrowDetectionResult(
            direction=direction,
            confidence=confidence,
            method="contour"
        )
    
    def _detect_gradient(self, crop: np.ndarray) -> ArrowDetectionResult:
        """Detect using gradient analysis."""
        # Convert to grayscale
        if len(crop.shape) == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop.copy()
        
        # Compute gradients
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Average gradient direction
        avg_gx = np.mean(gx)
        avg_gy = np.mean(gy)
        
        angle = np.degrees(np.arctan2(avg_gy, avg_gx))
        magnitude = np.sqrt(avg_gx**2 + avg_gy**2)
        
        # Map angle to direction
        if -45 <= angle < 45:
            direction = ArrowDirection.RIGHT
        elif 45 <= angle < 135:
            direction = ArrowDirection.DOWN
        elif -135 <= angle < -45:
            direction = ArrowDirection.UP
        else:
            direction = ArrowDirection.LEFT
        
        # Confidence based on gradient magnitude
        confidence = min(1.0, magnitude / 50.0)
        
        return ArrowDetectionResult(
            direction=direction,
            confidence=confidence,
            angle=angle,
            method="gradient"
        )
    
    def _detect_aspect_ratio(self, crop: np.ndarray) -> ArrowDetectionResult:
        """Fallback: detect based on aspect ratio."""
        h, w = crop.shape[:2]
        
        if w > h * 1.5:
            # Wider than tall - horizontal arrow
            # Check which side has more content
            left_half = crop[:, :w//2]
            right_half = crop[:, w//2:]
            
            if len(crop.shape) == 3:
                left_sum = np.sum(255 - cv2.cvtColor(left_half, cv2.COLOR_BGR2GRAY))
                right_sum = np.sum(255 - cv2.cvtColor(right_half, cv2.COLOR_BGR2GRAY))
            else:
                left_sum = np.sum(255 - left_half)
                right_sum = np.sum(255 - right_half)
            
            direction = ArrowDirection.RIGHT if right_sum > left_sum else ArrowDirection.LEFT
            
        elif h > w * 1.5:
            # Taller than wide - vertical arrow
            top_half = crop[:h//2, :]
            bottom_half = crop[h//2:, :]
            
            if len(crop.shape) == 3:
                top_sum = np.sum(255 - cv2.cvtColor(top_half, cv2.COLOR_BGR2GRAY))
                bottom_sum = np.sum(255 - cv2.cvtColor(bottom_half, cv2.COLOR_BGR2GRAY))
            else:
                top_sum = np.sum(255 - top_half)
                bottom_sum = np.sum(255 - bottom_half)
            
            direction = ArrowDirection.DOWN if bottom_sum > top_sum else ArrowDirection.UP
        else:
            direction = ArrowDirection.UNKNOWN
        
        return ArrowDetectionResult(
            direction=direction,
            confidence=0.5,
            method="aspect_ratio"
        )
