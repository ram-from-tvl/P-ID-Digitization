# P&ID Digitization

**Automated extraction of connectivity information from Piping and Instrumentation Diagrams using AI.**

This project provides a complete local pipeline for digitizing P&ID diagrams - detecting symbols, text, lines, and building a connectivity graph stored in Neo4j.

## Features

- **Symbol Detection** - YOLO11 model trained on 32 P&ID symbol classes
- **Text Detection** - EasyOCR for extracting equipment tags and labels
- **Line Detection** - HoughLinesP with Zhang-Suen thinning
- **Arrow Direction** - Template matching to detect flow direction
- **Graph Construction** - NetworkX with Neo4j persistence

## Quick Start

### Installation

```bash
git clone https://github.com/ram-from-tvl/P-ID-Digitization.git
cd P-ID-Digitization

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

### Usage

```python
from pid_digitization import PIDPipeline

pipeline = PIDPipeline(
    model_path="models/yolo/best.pt",
    use_neo4j=True
)

result = pipeline.process("your_pid.jpg")
print(f"Found {len(result.assets)} assets")
```

### Neo4j Setup

```bash
docker run -d --name neo4j-pid \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/pidpassword123 \
  neo4j:latest
```

## Project Structure

```
pid_digitization/
├── pid_digitization/
│   ├── pipeline.py
│   ├── config/settings.py
│   ├── detection/
│   │   ├── symbol_detector.py
│   │   ├── text_detector.py
│   │   ├── line_detector.py
│   │   └── arrow_detector.py
│   └── graph/
│       ├── graph_builder.py
│       └── neo4j_client.py
├── models/yolo/best.pt
├── requirements.txt
└── setup.py
```

## Symbol Classes (32)

Equipment, Instruments, Valves, Piping Fittings, and Arrows.

## Requirements

- Python 3.10+
- OpenCV contrib
- PyTorch 2.0+
- EasyOCR
- NetworkX
- Neo4j (optional)

## License

MIT License
