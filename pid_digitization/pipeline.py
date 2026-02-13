"""
P&ID Digitization Pipeline
============================
Complete end-to-end pipeline for P&ID diagram processing.
"""

import os
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
import cv2
import numpy as np

from .detection import SymbolDetector, TextDetector, LineDetector, ArrowDetector
from .detection.symbol_detector import Symbol, BoundingBox as SymbolBBox
from .detection.text_detector import TextRegion
from .detection.line_detector import LineSegment, BoundingBox as LineBBox
from .detection.arrow_detector import ArrowDirection
from .graph import GraphBuilder, Neo4jClient
from .graph.graph_builder import (
    Symbol as GraphSymbol,
    LineSegment as GraphLine,
    TextRegion as GraphText,
    BoundingBox as GraphBBox,
    Asset
)


@dataclass
class PipelineResult:
    """Complete result from P&ID digitization."""
    pid_id: str
    image_path: str
    image_size: Tuple[int, int]
    
    # Detection results
    symbols: List[Dict] = field(default_factory=list)
    text_regions: List[Dict] = field(default_factory=list)
    line_segments: List[Dict] = field(default_factory=list)
    arrow_directions: Dict[int, str] = field(default_factory=dict)
    
    # Graph results
    assets: List[Dict] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)
    
    # Performance
    timings: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "pid_id": self.pid_id,
            "image_path": self.image_path,
            "image_size": list(self.image_size),
            "counts": {
                "symbols": len(self.symbols),
                "text": len(self.text_regions),
                "lines": len(self.line_segments),
                "arrows": len(self.arrow_directions),
                "assets": len(self.assets)
            },
            "statistics": self.statistics,
            "timings": self.timings,
            "symbols": self.symbols,
            "text_regions": self.text_regions,
            "line_segments": self.line_segments,
            "arrow_directions": self.arrow_directions,
            "assets": self.assets
        }
    
    def save(self, path: str):
        """Save result to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
    
    @classmethod
    def load(cls, path: str) -> "PipelineResult":
        """Load result from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        return cls(
            pid_id=data["pid_id"],
            image_path=data["image_path"],
            image_size=tuple(data["image_size"]),
            symbols=data.get("symbols", []),
            text_regions=data.get("text_regions", []),
            line_segments=data.get("line_segments", []),
            arrow_directions=data.get("arrow_directions", {}),
            assets=data.get("assets", []),
            statistics=data.get("statistics", {}),
            timings=data.get("timings", {})
        )


class PIDPipeline:
    """
    Complete P&ID digitization pipeline.
    
    Processes P&ID images through:
    1. Symbol detection (YOLO11)
    2. Text detection (EasyOCR)
    3. Line detection (HoughLinesP + thinning)
    4. Arrow direction detection
    5. Graph construction (NetworkX)
    6. Neo4j persistence (optional)
    """
    
    def __init__(self,
                 model_path: str = None,
                 use_neo4j: bool = True,
                 neo4j_uri: str = "bolt://localhost:7687",
                 neo4j_user: str = "neo4j",
                 neo4j_password: str = "pidpassword123",
                 output_dir: str = "output",
                 verbose: bool = True):
        """
        Initialize the P&ID digitization pipeline.
        
        Args:
            model_path: Path to YOLO model weights
            use_neo4j: Enable Neo4j persistence
            neo4j_uri: Neo4j Bolt URI
            neo4j_user: Neo4j username
            neo4j_password: Neo4j password
            output_dir: Output directory for results
            verbose: Print progress messages
        """
        self.verbose = verbose
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Find model path
        if model_path is None:
            # Try common locations
            candidates = [
                "models/yolo/best.pt",
                "../models/yolo/best.pt",
                "best.pt"
            ]
            for candidate in candidates:
                if os.path.exists(candidate):
                    model_path = candidate
                    break
        
        # Initialize symbol detector
        self.symbol_detector = None
        if model_path and os.path.exists(model_path):
            try:
                self.symbol_detector = SymbolDetector(model_path)
                self._log(f"✓ Symbol detector loaded: {model_path}")
            except Exception as e:
                self._log(f"✗ Symbol detector failed: {e}")
        else:
            self._log(f"✗ YOLO model not found")
        
        # Initialize text detector
        self.text_detector = None
        try:
            self.text_detector = TextDetector()
            self._log("✓ Text detector initialized")
        except Exception as e:
            self._log(f"✗ Text detector failed: {e}")
        
        # Initialize line detector
        self.line_detector = LineDetector()
        self._log("✓ Line detector initialized")
        
        # Initialize arrow detector
        self.arrow_detector = ArrowDetector()
        self._log("✓ Arrow detector initialized")
        
        # Initialize graph builder
        self.graph_builder = GraphBuilder()
        self._log("✓ Graph builder initialized")
        
        # Initialize Neo4j client
        self.neo4j_client = None
        if use_neo4j:
            try:
                self.neo4j_client = Neo4jClient(
                    uri=neo4j_uri,
                    user=neo4j_user,
                    password=neo4j_password
                )
                if self.neo4j_client.test_connection():
                    self._log(f"✓ Neo4j connected: {neo4j_uri}")
                else:
                    self._log("✗ Neo4j connection failed")
                    self.neo4j_client = None
            except Exception as e:
                self._log(f"✗ Neo4j failed: {e}")
    
    def _log(self, msg: str):
        if self.verbose:
            print(msg)
    
    def process(self,
                image_path: str,
                pid_id: str = None,
                save_result: bool = True,
                save_visualization: bool = True) -> PipelineResult:
        """
        Process a P&ID image through the full pipeline.
        
        Args:
            image_path: Path to the P&ID image
            pid_id: Unique identifier (defaults to filename)
            save_result: Save JSON result
            save_visualization: Save annotated image
            
        Returns:
            PipelineResult with all detections and connections
        """
        start_total = time.perf_counter()
        timings = {}
        
        pid_id = pid_id or Path(image_path).stem
        
        self._log(f"\n{'='*50}")
        self._log(f"Processing: {image_path}")
        self._log(f"PID ID: {pid_id}")
        self._log(f"{'='*50}")
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        h, w = image.shape[:2]
        self._log(f"Image size: {w}x{h}")
        
        result = PipelineResult(
            pid_id=pid_id,
            image_path=image_path,
            image_size=(w, h)
        )
        
        # Step 1: Symbol Detection
        t0 = time.perf_counter()
        symbol_result = None
        if self.symbol_detector:
            self._log("\n[1/5] Symbol Detection...")
            symbol_result = self.symbol_detector.detect(image_path)
            result.symbols = [s.to_dict() for s in symbol_result.symbols]
            self._log(f"  → {len(result.symbols)} symbols detected")
        timings["symbol_detection"] = round(time.perf_counter() - t0, 3)
        
        # Step 2: Text Detection
        t0 = time.perf_counter()
        text_result = None
        if self.text_detector:
            self._log("\n[2/5] Text Detection...")
            text_result = self.text_detector.detect(image_path)
            result.text_regions = [t.to_dict() for t in text_result.regions]
            self._log(f"  → {len(result.text_regions)} text regions detected")
        timings["text_detection"] = round(time.perf_counter() - t0, 3)
        
        # Step 3: Line Detection
        t0 = time.perf_counter()
        self._log("\n[3/5] Line Detection...")
        
        # Convert bounding boxes for masking
        symbol_boxes = []
        if symbol_result:
            for s in symbol_result.symbols:
                symbol_boxes.append(LineBBox(
                    topX=s.bbox.topX * w,
                    topY=s.bbox.topY * h,
                    bottomX=s.bbox.bottomX * w,
                    bottomY=s.bbox.bottomY * h
                ))
        
        text_boxes = []
        if text_result:
            for t in text_result.regions:
                text_boxes.append(LineBBox(
                    topX=t.bbox.topX * w,
                    topY=t.bbox.topY * h,
                    bottomX=t.bbox.bottomX * w,
                    bottomY=t.bbox.bottomY * h
                ))
        
        line_result = self.line_detector.detect(image, symbol_boxes, text_boxes)
        result.line_segments = [l.to_dict() for l in line_result.line_segments]
        self._log(f"  → {len(result.line_segments)} line segments detected")
        timings["line_detection"] = round(time.perf_counter() - t0, 3)
        
        # Step 4: Arrow Direction Detection
        t0 = time.perf_counter()
        self._log("\n[4/5] Arrow Direction Detection...")
        
        arrow_count = 0
        if symbol_result:
            for sym in symbol_result.symbols:
                if sym.label in ["Arrow", "24"]:
                    # Crop arrow region
                    x1 = max(0, int(sym.bbox.topX * w) - 5)
                    y1 = max(0, int(sym.bbox.topY * h) - 5)
                    x2 = min(w, int(sym.bbox.bottomX * w) + 5)
                    y2 = min(h, int(sym.bbox.bottomY * h) + 5)
                    crop = image[y1:y2, x1:x2]
                    
                    if crop.size > 0:
                        arrow_result = self.arrow_detector.detect(crop)
                        result.arrow_directions[sym.id] = arrow_result.direction.value
                        arrow_count += 1
        
        self._log(f"  → {arrow_count} arrow directions detected")
        timings["arrow_detection"] = round(time.perf_counter() - t0, 3)
        
        # Step 5: Graph Construction
        t0 = time.perf_counter()
        self._log("\n[5/5] Graph Construction...")
        
        # Convert to graph types
        graph_symbols = []
        if symbol_result:
            for s in symbol_result.symbols:
                graph_symbols.append(GraphSymbol(
                    id=s.id,
                    label=s.label,
                    score=s.score,
                    bbox=GraphBBox(
                        topX=s.bbox.topX,
                        topY=s.bbox.topY,
                        bottomX=s.bbox.bottomX,
                        bottomY=s.bbox.bottomY
                    ),
                    text_associated=s.text_associated
                ))
        
        graph_lines = [
            GraphLine(**l) for l in result.line_segments
        ]
        
        graph_text = []
        if text_result:
            for t in text_result.regions:
                graph_text.append(GraphText(
                    id=t.id,
                    text=t.text,
                    bbox=GraphBBox(
                        topX=t.bbox.topX,
                        topY=t.bbox.topY,
                        bottomX=t.bbox.bottomX,
                        bottomY=t.bbox.bottomY
                    ),
                    confidence=t.confidence
                ))
        
        graph_result = self.graph_builder.build(
            symbols=graph_symbols,
            line_segments=graph_lines,
            text_regions=graph_text,
            arrow_directions=result.arrow_directions,
            pid_id=pid_id
        )
        
        result.assets = [a.to_dict() for a in graph_result.assets]
        result.statistics = graph_result.statistics
        self._log(f"  → {len(result.assets)} assets with connections")
        timings["graph_construction"] = round(time.perf_counter() - t0, 3)
        
        # Neo4j Persistence
        if self.neo4j_client:
            t0 = time.perf_counter()
            self._log("\n[+] Persisting to Neo4j...")
            try:
                stats = self.neo4j_client.persist_assets(
                    graph_result.assets, pid_id
                )
                result.statistics["neo4j"] = stats
                self._log(f"  → Saved {stats['assets']} assets, {stats['connections']} connections")
            except Exception as e:
                self._log(f"  ✗ Neo4j error: {e}")
            timings["neo4j_persist"] = round(time.perf_counter() - t0, 3)
        
        timings["total"] = round(time.perf_counter() - start_total, 3)
        result.timings = timings
        
        # Save results
        if save_result:
            json_path = os.path.join(self.output_dir, f"{pid_id}_result.json")
            result.save(json_path)
            self._log(f"\n✓ Result saved: {json_path}")
        
        if save_visualization:
            viz_path = os.path.join(self.output_dir, f"{pid_id}_visualization.jpg")
            self.visualize(result, image, viz_path)
            self._log(f"✓ Visualization saved: {viz_path}")
        
        # Summary
        self._log(f"\n{'='*50}")
        self._log("COMPLETE")
        self._log(f"{'='*50}")
        self._log(f"Total time: {timings['total']}s")
        
        return result
    
    def visualize(self,
                  result: PipelineResult,
                  image: np.ndarray = None,
                  output_path: str = None) -> np.ndarray:
        """
        Create visualization of pipeline results.
        
        Args:
            result: Pipeline result to visualize
            image: Image array (loads from result.image_path if None)
            output_path: Path to save visualization (optional)
            
        Returns:
            Annotated image array
        """
        if image is None:
            image = cv2.imread(result.image_path)
        
        image = image.copy()
        h, w = image.shape[:2]
        
        # Draw symbols
        for sym in result.symbols:
            bbox = sym["bbox"]
            x1 = int(bbox["topX"] * w)
            y1 = int(bbox["topY"] * h)
            x2 = int(bbox["bottomX"] * w)
            y2 = int(bbox["bottomY"] * h)
            
            # Color by type
            label = sym["label"]
            if label.startswith("Equipment"):
                color = (0, 0, 255)  # Red
            elif label.startswith("Instrument"):
                color = (255, 0, 0)  # Blue
            elif label in ["Arrow", "24"]:
                color = (0, 255, 0)  # Green
            else:
                color = (128, 128, 128)
            
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # Label
            short_label = label.split("/")[-1][:12]
            cv2.putText(image, short_label, (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Draw text regions
        for text in result.text_regions:
            bbox = text["bbox"]
            x1 = int(bbox["topX"] * w)
            y1 = int(bbox["topY"] * h)
            x2 = int(bbox["bottomX"] * w)
            y2 = int(bbox["bottomY"] * h)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 1)
        
        # Draw lines
        for line in result.line_segments:
            x1 = int(line["startX"] * w)
            y1 = int(line["startY"] * h)
            x2 = int(line["endX"] * w)
            y2 = int(line["endY"] * h)
            cv2.line(image, (x1, y1), (x2, y2), (255, 0, 255), 1)
        
        if output_path:
            cv2.imwrite(output_path, image)
        
        return image
    
    def close(self):
        """Clean up resources."""
        if self.neo4j_client:
            self.neo4j_client.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
