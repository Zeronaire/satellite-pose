from typing import Any, Dict
import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.transforms import functional as F

class LandmarkHead(nn.Module):
    def __init__(self, num_landmarks: int, backbone_feature_dim: int = 512):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(backbone_feature_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, num_landmarks * 2)
        )

    def forward(self, x):
        return self.fc(x)

class Regressor:
    """
    Landmark regressor.
    Config keys:
      - device
      - num_landmarks: int (required)
      - pretrained_backbone: bool
      - weights_path: optional path to saved model .pth
      - input_size: int
    """
    def __init__(self, cfg: Dict[str, Any]):
        self.device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        self.num_landmarks = int(cfg.get("num_landmarks", 8))
        self.input_size = cfg.get("input_size", 128)
        self.model = self._build_model(cfg).to(self.device)
        self.model.eval()

    def _build_model(self, cfg: Dict[str, Any]) -> nn.Module:
        # Use a small ResNet backbone and a head for landmark regression
        backbone = models.resnet18(pretrained=cfg.get("pretrained_backbone", False))
        backbone_feature_dim = backbone.fc.in_features
        modules = list(backbone.children())[:-1]  # remove last FC
        backbone_feat = nn.Sequential(*modules)
        head = LandmarkHead(num_landmarks=self.num_landmarks, backbone_feature_dim=backbone_feature_dim)
        model = nn.Sequential(backbone_feat, head)
        weights_path = cfg.get("weights_path")
        if weights_path:
            state = torch.load(weights_path, map_location="cpu")
            model.load_state_dict(state)
        return model

    def _preprocess(self, crop: np.ndarray) -> torch.Tensor:
        img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.input_size, self.input_size)).astype("float32") / 255.0
        tensor = F.to_tensor(img)
        return tensor.to(self.device)

    def predict(self, image: np.ndarray, detection: Dict[str, Any]) -> np.ndarray:
        """
        Given the full image and a detection with 'bbox' [x,y,w,h],
        return landmarks as an (N,2) numpy array in image coordinates.
        """
        x, y, w, h = detection["bbox"]
        x1 = int(round(x))
        y1 = int(round(y))
        x2 = int(round(x + w))
        y2 = int(round(y + h))
        h_img, w_img = image.shape[:2]
        x1 = max(0, min(x1, w_img - 1))
        x2 = max(0, min(x2, w_img))
        y1 = max(0, min(y1, h_img - 1))
        y2 = max(0, min(y2, h_img))

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((0,2), dtype=np.float32)

        inp = self._preprocess(crop).unsqueeze(0)  # [1,C,H,W]
        with torch.no_grad():
            out = self.model(inp)  # [1, num_landmarks*2]
        out = out.cpu().numpy().reshape(-1, 2)  # assumed normalized in [0,1]
        out_clipped = np.clip(out, 0.0, 1.0)
        landmarks_img = out_clipped * np.array([crop.shape[1], crop.shape[0]])[None, :]
        landmarks_img[:, 0] += x1
        landmarks_img[:, 1] += y1
        return landmarks_img.astype(np.float32)
