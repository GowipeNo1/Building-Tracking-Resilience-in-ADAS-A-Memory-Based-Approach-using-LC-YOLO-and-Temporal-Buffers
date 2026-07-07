import cv2
import torch
import numpy as np
from collections import deque
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, config):
        """
        Layer 1: Perception Backbone
        Initializes the ADAS Object Detector using YOLO11s.
        Optimized for raw detection and high-frequency tracking.
        """
        self.config = config
        
        # 1. Load YOLO11s (Best trade-off for RTX 50-series)
        model_path = config['models'].get('obj_model_path', 'yolo11s.pt')
        self.model = YOLO(model_path) 
        
        # 2. Configure Thresholds
        self.conf = config['thresholds'].get('conf_threshold', 0.25)
        self.classes = config['models'].get('target_classes', [2, 3, 5, 7])
        
        # 3. Label Mapping (Full IDD Set)
        self.labels = {
            0: 'Person', 1: 'Rider', 2: 'Motorcycle', 3: 'Bicycle', 4: 'Auto-rickshaw',
            5: 'Rickshaw', 6: 'Car', 7: 'Bus', 8: 'Truck', 9: 'Tractor', 10: 'Animal',
            11: 'Traffic Sign', 12: 'Traffic Light', 13: 'Pothole', 14: 'Speed Bump', 15: 'Construction Barrier'
        }

    def process_frame(self, frame):
        """
        Runs tracking inference and returns structured data including segmentation masks.
        """
        results = self.model.track(
            source=frame, 
            conf=self.conf, 
            classes=self.classes, 
            persist=True, 
            verbose=False
        )
        
        detections = []
        
        if results and results[0].boxes:
            res = results[0]
            for i, box in enumerate(res.boxes):
                # Basic Detection Data
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                coords = box.xyxy[0].cpu().numpy().tolist() 
                track_id = int(box.id[0]) if box.id is not None else -1
                
                # Centroid
                cx = (coords[0] + coords[2]) / 2
                cy = (coords[1] + coords[3]) / 2
                
                det_data = {
                    "track_id": track_id,
                    "box": coords,
                    "center": (cx, cy),
                    "class_id": cls_id,
                    "label": self.labels.get(cls_id, "Object"),
                    "conf": round(conf_val, 2)
                }

                # Extract Mask if available (YOLOv26-seg specific)
                if res.masks is not None:
                    det_data["mask"] = res.masks.xy[i] # Polygon coordinates
                
                detections.append(det_data)
                
        return detections