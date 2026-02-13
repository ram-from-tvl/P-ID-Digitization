"""
Graph Construction using NetworkX
===================================
Builds connectivity graph from P&ID detections.
"""

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Tuple, Optional, Any
import numpy as np

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False

try:
    from shapely.geometry import LineString, box
    from shapely.ops import nearest_points
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False


class FlowDirection(Enum):
    """Flow direction between connected nodes."""
    UPSTREAM = "upstream"
    DOWNSTREAM = "downstream"
    BIDIRECTIONAL = "bidirectional"
    UNKNOWN = "unknown"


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
    
    def to_polygon(self):
        """Convert to Shapely polygon."""
        if not SHAPELY_AVAILABLE:
            raise ImportError("shapely required for polygon operations")
        return box(self.topX, self.topY, self.bottomX, self.bottomY)
    
    def to_dict(self) -> dict:
        return {
            "topX": self.topX,
            "topY": self.topY,
            "bottomX": self.bottomX,
            "bottomY": self.bottomY
        }


@dataclass
class Symbol:
    """Symbol node in the graph."""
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
class LineSegment:
    """Line segment in the graph."""
    startX: float
    startY: float
    endX: float
    endY: float
    
    @property
    def length(self) -> float:
        return ((self.endX - self.startX)**2 + (self.endY - self.startY)**2)**0.5
    
    @property
    def center(self) -> Tuple[float, float]:
        return (
            (self.startX + self.endX) / 2,
            (self.startY + self.endY) / 2
        )
    
    def to_shapely(self):
        """Convert to Shapely LineString."""
        if not SHAPELY_AVAILABLE:
            raise ImportError("shapely required")
        return LineString([
            (self.startX, self.startY),
            (self.endX, self.endY)
        ])
    
    def to_dict(self) -> dict:
        return {
            "startX": self.startX,
            "startY": self.startY,
            "endX": self.endX,
            "endY": self.endY
        }


@dataclass
class TextRegion:
    """Text region for association."""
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
class Connection:
    """A connection between assets."""
    target_id: int
    target_label: str
    target_text: Optional[str]
    flow_direction: FlowDirection
    
    def to_dict(self) -> dict:
        return {
            "target_id": self.target_id,
            "target_label": self.target_label,
            "target_text": self.target_text,
            "flow_direction": self.flow_direction.value
        }


@dataclass
class Asset:
    """An asset (equipment/instrument) with connections."""
    id: int
    label: str
    text_associated: Optional[str]
    bbox: BoundingBox
    connections: List[Connection] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "text_associated": self.text_associated,
            "bbox": self.bbox.to_dict(),
            "connections": [c.to_dict() for c in self.connections]
        }


@dataclass
class GraphResult:
    """Result from graph construction."""
    assets: List[Asset] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)
    graph: Any = None  # NetworkX graph
    
    def to_dict(self) -> dict:
        return {
            "asset_count": len(self.assets),
            "statistics": self.statistics,
            "assets": [a.to_dict() for a in self.assets]
        }


class GraphConfig:
    """Configuration for graph construction."""
    
    def __init__(self,
                 line_buffer: float = 0.012,
                 distance_threshold_symbols: float = 0.025,
                 distance_threshold_text: float = 0.02,
                 symbol_to_symbol_distance: float = 0.04,
                 arrow_labels: List[str] = None,
                 asset_prefixes: List[str] = None):
        self.line_buffer = line_buffer
        self.distance_threshold_symbols = distance_threshold_symbols
        self.distance_threshold_text = distance_threshold_text
        self.symbol_to_symbol_distance = symbol_to_symbol_distance
        self.arrow_labels = arrow_labels or ["Arrow", "24"]
        self.asset_prefixes = asset_prefixes or [
            "Equipment/",
            "Instrument/Indicator/",
            "Instrument/Valve/"
        ]


class GraphBuilder:
    """
    Graph construction for P&ID diagrams.
    
    Builds a connectivity graph from symbols, lines, and text,
    then extracts asset connections and flow directions.
    """
    
    def __init__(self, config: GraphConfig = None):
        """
        Initialize the graph builder.
        
        Args:
            config: Graph construction configuration
        """
        if not NETWORKX_AVAILABLE:
            raise ImportError("networkx required. Install with: pip install networkx")
        if not SHAPELY_AVAILABLE:
            raise ImportError("shapely required. Install with: pip install shapely")
        
        self.config = config or GraphConfig()
        self.graph = None
    
    def build(self,
              symbols: List[Symbol],
              line_segments: List[LineSegment],
              text_regions: List[TextRegion] = None,
              arrow_directions: Dict[int, str] = None,
              pid_id: str = "default") -> GraphResult:
        """
        Build connectivity graph from detections.
        
        Args:
            symbols: Detected symbols
            line_segments: Detected line segments
            text_regions: Detected text regions
            arrow_directions: Arrow ID to direction mapping
            pid_id: Unique identifier for this P&ID
            
        Returns:
            GraphResult with assets and connections
        """
        text_regions = text_regions or []
        arrow_directions = arrow_directions or {}
        
        # Initialize graph
        self.graph = nx.Graph()
        
        # Step 1: Add symbol nodes
        for sym in symbols:
            self.graph.add_node(
                f"symbol_{sym.id}",
                type="symbol",
                label=sym.label,
                score=sym.score,
                bbox=sym.bbox,
                text=sym.text_associated
            )
        
        # Step 2: Add line segment nodes
        for i, line in enumerate(line_segments):
            self.graph.add_node(
                f"line_{i}",
                type="line",
                segment=line
            )
        
        # Step 3: Connect lines to nearby symbols
        self._connect_lines_to_symbols(symbols, line_segments)
        
        # Step 4: Connect lines to each other (near endpoints)
        self._connect_lines_to_lines(line_segments)
        
        # Step 5: Connect nearby symbols directly
        self._connect_symbols_directly(symbols)
        
        # Step 6: Apply arrow directions
        self._apply_arrow_directions(symbols, arrow_directions)
        
        # Step 7: Associate text with symbols
        if text_regions:
            self._associate_text(symbols, text_regions)
        
        # Step 8: Extract asset connectivities via BFS
        assets = self._extract_assets(symbols)
        
        statistics = {
            "pid_id": pid_id,
            "total_symbols": len(symbols),
            "total_lines": len(line_segments),
            "total_text": len(text_regions),
            "total_arrows": len(arrow_directions),
            "final_nodes": self.graph.number_of_nodes(),
            "final_edges": self.graph.number_of_edges(),
            "assets_found": len(assets)
        }
        
        return GraphResult(
            assets=assets,
            statistics=statistics,
            graph=self.graph
        )
    
    def _connect_lines_to_symbols(self,
                                   symbols: List[Symbol],
                                   lines: List[LineSegment]):
        """Connect line endpoints to nearby symbols."""
        threshold = self.config.distance_threshold_symbols
        
        for i, line in enumerate(lines):
            line_node = f"line_{i}"
            line_geom = line.to_shapely()
            
            for sym in symbols:
                sym_poly = sym.bbox.to_polygon()
                
                # Check intersection or close proximity
                if line_geom.intersects(sym_poly):
                    self.graph.add_edge(line_node, f"symbol_{sym.id}")
                else:
                    dist = line_geom.distance(sym_poly)
                    if dist < threshold:
                        self.graph.add_edge(line_node, f"symbol_{sym.id}")
    
    def _connect_lines_to_lines(self, lines: List[LineSegment]):
        """Connect line segments that share endpoints."""
        threshold = self.config.line_buffer
        
        for i, line1 in enumerate(lines):
            for j, line2 in enumerate(lines):
                if i >= j:
                    continue
                
                # Check endpoint proximity
                endpoints1 = [(line1.startX, line1.startY), (line1.endX, line1.endY)]
                endpoints2 = [(line2.startX, line2.startY), (line2.endX, line2.endY)]
                
                for p1 in endpoints1:
                    for p2 in endpoints2:
                        dist = ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5
                        if dist < threshold:
                            self.graph.add_edge(f"line_{i}", f"line_{j}")
                            break
    
    def _connect_symbols_directly(self, symbols: List[Symbol]):
        """Connect symbols that are very close to each other."""
        threshold = self.config.symbol_to_symbol_distance
        
        for i, sym1 in enumerate(symbols):
            for j, sym2 in enumerate(symbols):
                if i >= j:
                    continue
                
                poly1 = sym1.bbox.to_polygon()
                poly2 = sym2.bbox.to_polygon()
                
                dist = poly1.distance(poly2)
                if dist < threshold:
                    self.graph.add_edge(f"symbol_{sym1.id}", f"symbol_{sym2.id}")
    
    def _apply_arrow_directions(self,
                                 symbols: List[Symbol],
                                 arrow_directions: Dict[int, str]):
        """Apply flow directions from arrows to edges."""
        for sym_id, direction in arrow_directions.items():
            node_id = f"symbol_{sym_id}"
            if node_id in self.graph:
                self.graph.nodes[node_id]["arrow_direction"] = direction
    
    def _associate_text(self,
                        symbols: List[Symbol],
                        text_regions: List[TextRegion]):
        """Associate text with nearby symbols."""
        threshold = self.config.distance_threshold_text
        
        for sym in symbols:
            if sym.text_associated:
                continue
            
            sym_poly = sym.bbox.to_polygon()
            best_text = None
            best_dist = float('inf')
            
            for text in text_regions:
                text_poly = text.bbox.to_polygon()
                dist = sym_poly.distance(text_poly)
                
                if dist < best_dist and dist < threshold:
                    # Prefer text below or to the right
                    text_cy = (text.bbox.topY + text.bbox.bottomY) / 2
                    sym_cy = (sym.bbox.topY + sym.bbox.bottomY) / 2
                    
                    if text_cy >= sym_cy or dist < threshold / 2:
                        best_text = text.text
                        best_dist = dist
            
            if best_text:
                sym.text_associated = best_text
                # Update graph node
                node_id = f"symbol_{sym.id}"
                if node_id in self.graph:
                    self.graph.nodes[node_id]["text"] = best_text
    
    def _extract_assets(self, symbols: List[Symbol]) -> List[Asset]:
        """Extract assets and their connections via BFS traversal."""
        assets = []
        
        # Find asset symbols
        asset_symbols = [
            sym for sym in symbols
            if any(sym.label.startswith(prefix) 
                   for prefix in self.config.asset_prefixes)
        ]
        
        for sym in asset_symbols:
            connections = self._find_connections(sym, asset_symbols)
            
            assets.append(Asset(
                id=sym.id,
                label=sym.label,
                text_associated=sym.text_associated,
                bbox=sym.bbox,
                connections=connections
            ))
        
        return assets
    
    def _find_connections(self,
                          source: Symbol,
                          all_assets: List[Symbol]) -> List[Connection]:
        """Find connections to other assets via BFS."""
        connections = []
        source_node = f"symbol_{source.id}"
        
        if source_node not in self.graph:
            return connections
        
        # BFS to find connected assets
        visited = set()
        queue = [(source_node, None)]  # (node, direction from arrow)
        
        while queue:
            current, flow_dir = queue.pop(0)
            
            if current in visited:
                continue
            visited.add(current)
            
            # Check if this is an asset (not source)
            if current.startswith("symbol_"):
                sym_id = int(current.split("_")[1])
                
                if sym_id != source.id:
                    # Check if it's an asset
                    target = next((s for s in all_assets if s.id == sym_id), None)
                    
                    if target:
                        # Determine flow direction
                        direction = FlowDirection.BIDIRECTIONAL
                        if flow_dir == "downstream":
                            direction = FlowDirection.DOWNSTREAM
                        elif flow_dir == "upstream":
                            direction = FlowDirection.UPSTREAM
                        
                        connections.append(Connection(
                            target_id=target.id,
                            target_label=target.label,
                            target_text=target.text_associated,
                            flow_direction=direction
                        ))
                        continue  # Don't traverse beyond assets
            
            # Add neighbors to queue
            for neighbor in self.graph.neighbors(current):
                if neighbor not in visited:
                    # Check for arrow direction
                    new_dir = flow_dir
                    if current.startswith("symbol_"):
                        node_data = self.graph.nodes.get(current, {})
                        if "arrow_direction" in node_data:
                            arrow_dir = node_data["arrow_direction"]
                            if arrow_dir in ["right", "down"]:
                                new_dir = "downstream"
                            elif arrow_dir in ["left", "up"]:
                                new_dir = "upstream"
                    
                    queue.append((neighbor, new_dir))
        
        return connections
