import os
import numpy as np
from object_detection.detector import Detector
from landmark_regression.regressor import Regressor
from pose_refinement.refiner import Refiner
import cv2

def test_pipeline_runs(tmp_path):
    # create a dummy image
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # draw a white rectangle as a pseudo-object
    cv2.rectangle(img, (200, 150), (400, 350), (255,255,255), -1)
    tmp_img = tmp_path / "img.jpg"
    cv2.imwrite(str(tmp_img), img)

    det_cfg = {"device": "cpu", "conf_thresh": 0.0, "pretrained": False}
    detector = Detector(det_cfg)

    # Because detector without pretrained weights will return nothing meaningful,
    # we bypass detection and create a dummy bbox here for testing regress/refine flow.
    dummy_det = {"bbox": [200,150,200,200], "score": 1.0}

    reg_cfg = {"device": "cpu", "num_landmarks": 4, "input_size": 64, "pretrained_backbone": False}
    regressor = Regressor(reg_cfg)

    # Create dummy landmarks that correspond to model_points below
    landmarks = np.array([[200+10, 150+10],
                          [200+190, 150+10],
                          [200+10, 150+190],
                          [200+190, 150+190]], dtype=np.float32)

    ref_cfg = {
        "camera_matrix": [[800,0,320],[0,800,240],[0,0,1]],
        "dist_coeffs": [0,0,0,0,0],
        "model_points": [[0,0,0],[1,0,0],[0,1,0],[1,1,0]],
        "solve_method": "ITERATIVE"
    }
    refiner = Refiner(ref_cfg)
    res = refiner.refine(landmarks)
    assert isinstance(res, dict)
