"""P&ID Digitization Package Setup"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="pid_digitization",
    version="1.0.0",
    author="P&ID Digitization Team",
    description="Local P&ID digitization using YOLO, EasyOCR, and Neo4j",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/pid-digitization",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.21.0",
        "opencv-contrib-python>=4.8.0",
        "Pillow>=9.0.0",
        "ultralytics>=8.0.0",
        "torch>=2.0.0",
        "easyocr>=1.7.0",
        "networkx>=3.0",
        "shapely>=2.0.0",
        "neo4j>=5.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "pid-digitize=pid_digitization.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "pid_digitization": ["models/yolo/*.pt"],
    },
)
