from typing import Any, Dict, List
import numpy as np
import cv2
import torch
import torchvision
from torchvision.transforms import functional as F

class Detector:
    """
    Object detector implementation using torchvision Faster R-CNN as a default.
    Configuration keys:
      - device: "cpu" or "cuda"
      - conf_thresh: float (0..1)
      - model_name: optional (currently uses 'fasterrcnn_resnet50_fpn' if not specified)
      - pretrained: bool (download pretrained weights if True)
      - num_classes: int (for custom head)
      - weights_path: optional path to a saved .pth to load state_dict()
    """
    def __init__(self, cfg: Dict[str, Any]):
        self.device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        self.conf_thresh = cfg.get("conf_thresh", 0.5)
        self.model = self._build_model(cfg).to(self.device)
        self.model.eval()

    def _build_model(self, cfg: Dict[str, Any]) -> torch.nn.Module:
        name = cfg.get("model_name", "fasterrcnn_resnet50_fpn")
        pretrained = cfg.get("pretrained", True)
        if name == "fasterrcnn_resnet50_fpn":
            model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=pretrained)
            weights_path = cfg.get("weights_path")
            if weights_path:
                state = torch.load(weights_path, map_location="cpu")
                model.load_state_dict(state)
            return model
        raise ValueError(f"Unsupported detector model name: {name}")

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        # image: BGR uint8
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_tensor = F.to_tensor(img_rgb)  # [C,H,W], float in [0,1]
        return img_tensor.to(self.device)

    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run object detection on image. Returns a list of detections:
        dict with keys 'bbox' (x,y,w,h), 'score' (float), 'label' (int)
        """
        inp = self._preprocess(image)
        with torch.no_grad():
            outputs = self.model([inp])
        out = outputs[0]
        boxes = out["boxes"].cpu().numpy()  # [N,4] in [x1,y1,x2,y2]
        scores = out["scores"].cpu().numpy()
        labels = out.get("labels", None)
        if labels is not None:
            labels = labels.cpu().numpy()

        results = []
        for i, score in enumerate(scores):
            if score < self.conf_thresh:
                continue
            x1, y1, x2, y2 = boxes[i]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            det = {"bbox": [float(x1), float(y1), float(w), float(h)], "score": float(score)}
            if labels is not None:
                det["label"] = int(labels[i])
            results.append(det)
        return results
