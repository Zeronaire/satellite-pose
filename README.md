# satellite-pose

Python port of a satellite pose estimation pipeline.

Contents:
- object_detection: detection module (Faster R-CNN by default)
- landmark_regression: landmark regressor (ResNet backbone + head)
- pose_refinement: solvePnP-based pose refinement
- main.py: simple CLI to run pipeline end-to-end
- config.yaml: example config
- tests: pytest test ensuring pipeline wiring runs

Quick start:
1. Create and activate a Python 3.9+ environment.
2. Install dependencies:
   pip install -r requirements.txt
3. Edit config.yaml: set test_image, optional weights, camera matrix and model_points.
4. Run:
   python main.py --config config.yaml

Notes:
- Replace weights_path in config.yaml with your trained PyTorch weights if available.
- The regressor assumes its output is normalized to [0,1] per cropped input — if your model uses another convention, adjust landmark scaling in landmark_regression/regressor.py.
- The pipeline is written to be easy to adapt to your exact models and data.
