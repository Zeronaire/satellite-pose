from typing import Any, Dict
import numpy as np
import cv2

class Refiner:
    """
    Pose refiner using OpenCV solvePnP.
    Config keys:
      - camera_matrix: 3x3 list
      - dist_coeffs: list of distortion coefficients (optional)
      - model_points: list of 3D points (Nx3) corresponding to landmarks
      - solve_method: one of 'ITERATIVE' | 'P3P' | 'EPnP'
    """
    FLAG_MAP = {
        "ITERATIVE": cv2.SOLVEPNP_ITERATIVE,
        "P3P": cv2.SOLVEPNP_P3P,
        "EPnP": cv2.SOLVEPNP_EPNP
    }

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.camera_matrix = np.array(cfg.get("camera_matrix", [[1,0,0],[0,1,0],[0,0,1]]), dtype=np.float32)
        self.dist_coeffs = np.array(cfg.get("dist_coeffs", [0,0,0,0,0]), dtype=np.float32)
        self.model_points = np.array(cfg.get("model_points", []), dtype=np.float32)
        if self.model_points.ndim == 1 and self.model_points.size == 3:
            self.model_points = self.model_points.reshape(1,3)
        self.flag = self.FLAG_MAP.get(cfg.get("solve_method", "ITERATIVE"), cv2.SOLVEPNP_ITERATIVE)

    def refine(self, landmarks):
        """
        landmarks: (N,2) numpy array of 2D image points
        returns dict with keys 'success', 'R' (3x3), 't' (3,), 'rvec', 'tvec'
        """
        if landmarks is None or landmarks.size == 0:
            return {"success": False, "error": "No landmarks provided"}

        if self.model_points.size == 0:
            return {"success": False, "error": "No 3D model points configured in refiner"}

        if landmarks.shape[0] != self.model_points.shape[0]:
            return {"success": False, "error": "Number of 2D landmarks does not match 3D model points"}

        try:
            retval, rvec, tvec = cv2.solvePnP(self.model_points, landmarks.astype(np.float32), self.camera_matrix, self.dist_coeffs, flags=self.flag)
            if not retval:
                return {"success": False, "error": "solvePnP failed"}
            R, _ = cv2.Rodrigues(rvec)
            return {"success": True, "R": R.tolist(), "t": tvec.flatten().tolist(), "rvec": rvec.flatten().tolist(), "tvec": tvec.flatten().tolist()}
        except Exception as e:
            return {"success": False, "error": str(e)}
