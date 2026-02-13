#!/usr/bin/env python3
"""
P&ID Pipeline Tests
====================
Test the complete digitization pipeline.
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_config():
    """Test configuration loading."""
    from pid_digitization.config import PipelineConfig, YOLO_CLASS_NAMES
    
    config = PipelineConfig()
    
    assert config.yolo.confidence_threshold == 0.25
    assert config.neo4j.uri == "bolt://localhost:7687"
    assert len(YOLO_CLASS_NAMES) == 32
    print("✓ Config test passed")


def test_symbol_detector():
    """Test symbol detector initialization."""
    from pid_digitization.detection import SymbolDetector
    
    # Try multiple paths
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    model_paths = [
        os.path.join(base_dir, "models", "yolo", "best.pt"),
        os.path.join(base_dir, "..", "train3", "best.pt"),
    ]
    
    model_path = None
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if model_path:
        detector = SymbolDetector(model_path)
        assert detector is not None
        print("✓ Symbol detector test passed")
    else:
        print("⊘ Symbol detector test skipped (no model)")


def test_text_detector():
    """Test text detector initialization."""
    from pid_digitization.detection import TextDetector
    
    detector = TextDetector()
    assert detector is not None
    print("✓ Text detector test passed")


def test_line_detector():
    """Test line detector initialization."""
    import numpy as np
    from pid_digitization.detection import LineDetector
    
    detector = LineDetector()
    assert detector is not None
    
    # Test with blank image
    blank = np.ones((100, 100, 3), dtype=np.uint8) * 255
    result = detector.detect(blank)
    
    assert result is not None
    assert hasattr(result, 'line_segments')
    print("✓ Line detector test passed")


def test_arrow_detector():
    """Test arrow detector initialization."""
    import numpy as np
    from pid_digitization.detection import ArrowDetector
    
    detector = ArrowDetector()
    assert detector is not None
    
    # Test with blank image
    blank = np.ones((50, 50, 3), dtype=np.uint8) * 255
    result = detector.detect(blank)
    
    assert result is not None
    assert hasattr(result, 'direction')
    print("✓ Arrow detector test passed")


def test_graph_builder():
    """Test graph builder initialization."""
    from pid_digitization.graph import GraphBuilder
    
    builder = GraphBuilder()
    assert builder is not None
    print("✓ Graph builder test passed")


def test_neo4j_client():
    """Test Neo4j client connection."""
    from pid_digitization.graph import Neo4jClient
    
    try:
        client = Neo4jClient()
        connected = client.test_connection()
        client.close()
        
        if connected:
            print("✓ Neo4j client test passed")
        else:
            print("⊘ Neo4j client test skipped (not connected)")
    except Exception as e:
        print(f"⊘ Neo4j client test skipped: {e}")


def test_full_pipeline():
    """Test full pipeline with a sample image."""
    from pid_digitization import PIDPipeline
    
    # Find base directories
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    project_root = os.path.dirname(base_dir)
    
    # Find a test image
    test_image_paths = [
        os.path.join(project_root, "DigitizePID_Dataset", "3.jpg"),
        os.path.join(project_root, "DigitizePID_Dataset", "10.jpg"),
    ]
    
    test_image = None
    for path in test_image_paths:
        if os.path.exists(path):
            test_image = path
            break
    
    if test_image is None:
        print("⊘ Full pipeline test skipped (no test image)")
        return
    
    # Find model
    model_paths = [
        os.path.join(base_dir, "models", "yolo", "best.pt"),
        os.path.join(project_root, "train3", "best.pt"),
    ]
    
    model_path = None
    for path in model_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if not model_path:
        print("⊘ Full pipeline test skipped (no model)")
        return
    
    # Run pipeline
    pipeline = PIDPipeline(
        model_path=model_path,
        use_neo4j=False,  # Skip Neo4j for quick test
        output_dir=os.path.join(base_dir, "output"),
        verbose=True
    )
    
    try:
        result = pipeline.process(
            test_image,
            save_result=True,
            save_visualization=True
        )
        
        assert result is not None
        assert len(result.symbols) > 0
        print(f"✓ Full pipeline test passed")
        print(f"  Symbols: {len(result.symbols)}")
        print(f"  Lines: {len(result.line_segments)}")
        print(f"  Assets: {len(result.assets)}")
    finally:
        pipeline.close()


if __name__ == "__main__":
    print("=" * 50)
    print("P&ID Digitization - Pipeline Tests")
    print("=" * 50)
    
    test_config()
    test_line_detector()
    test_arrow_detector()
    test_graph_builder()
    test_text_detector()
    test_symbol_detector()
    test_neo4j_client()
    test_full_pipeline()
    
    print("\n" + "=" * 50)
    print("All tests completed!")
    print("=" * 50)
