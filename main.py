"""
Entry point to run detection -> landmark regression -> pose refinement pipeline.
Usage:
    python main.py --config config.yaml
"""
import argparse
import yaml
import cv2
from object_detection.detector import Detector
from landmark_regression.regressor import Regressor
from pose_refinement.refiner import Refiner

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to config yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    detector = Detector(cfg.get("detection", {}))
    regressor = Regressor(cfg.get("landmark", {}))
    refiner = Refiner(cfg.get("refinement", {}))

    img = cv2.imread(cfg["test_image"])
    if img is None:
        raise FileNotFoundError(f"Test image not found: {cfg['test_image']}")

    detections = detector.detect(img)
    results = []

    for det in detections:
        landmarks = regressor.predict(img, det)
        pose = refiner.refine(landmarks)
        results.append({"bbox": det["bbox"], "score": det["score"], "landmarks": landmarks.tolist() if hasattr(landmarks, "tolist") else [], "pose": pose})

    import json
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
