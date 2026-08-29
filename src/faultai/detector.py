import glob
import os

import numpy as np
from ultralytics import YOLO

from .device import device

DEFAULT_WEIGHTS_DIR = "weights"


class YOLODetector:
    """Single-model YOLO detector."""

    def __init__(self, model_path: str, device=device):
        self.model = YOLO(model_path)
        self.device = device
        self.names = self.model.names

    def detect(self, image):
        results = self.model(np.array(image), device=self.device)

        detections = []
        for box in results[0].boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])

            detections.append({
                "fault_type": self.names[cls_id],
                "confidence": round(conf, 3),
                "bbox": xyxy.tolist(),
            })

        return detections


class MultiYOLODetector:
    """Runs every YOLO model found in a directory and returns the best detections.

    ``detect`` returns a tuple ``(detections, best_model_name)`` where the model
    with the highest-confidence detection is chosen. Falls back to the official
    ``yolov8n`` sample model when no weights are present.
    """

    def __init__(self, weights_dir: str = DEFAULT_WEIGHTS_DIR, device=device):
        self.device = device
        self.models = {}
        self.all_names = {}

        pt_files = glob.glob(os.path.join(weights_dir, "*.pt"))
        if not pt_files:
            model = YOLO("yolov8n.pt")
            self.models["default"] = model
            self.all_names["default"] = model.names
        else:
            for pt_path in pt_files:
                name = os.path.splitext(os.path.basename(pt_path))[0]
                model = YOLO(pt_path)
                self.models[name] = model
                self.all_names[name] = model.names

    @property
    def model_types(self):
        return list(self.models.keys())

    def detect(self, image):
        best_model_name = None
        best_detections = []
        best_max_conf = 0

        for model_name, model in self.models.items():
            results = model(np.array(image), device=self.device)
            detections = []
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])

                detections.append({
                    "fault_type": self.all_names[model_name][cls_id],
                    "confidence": round(conf, 3),
                    "bbox": xyxy.tolist(),
                })
            if detections:
                max_conf = max(d["confidence"] for d in detections)
                if max_conf > best_max_conf:
                    best_max_conf = max_conf
                    best_model_name = model_name
                    best_detections = detections

        return best_detections, best_model_name
