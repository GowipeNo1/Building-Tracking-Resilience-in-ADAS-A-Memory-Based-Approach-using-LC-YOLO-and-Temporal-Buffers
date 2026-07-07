import cv2
import torch
import numpy as np
import sys
import os

# Add YOLOPv2 source to path for utils
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
YOLOP_DIR = os.path.join(SCRIPT_DIR, "..", "..", "models", "YOLOPv2-main")
if YOLOP_DIR not in sys.path:
    sys.path.append(YOLOP_DIR)

try:
    from utils.utils import non_max_suppression, driving_area_mask, lane_line_mask, scale_coords
except ImportError:
    print("[ERROR] YOLOPv2 Utils not found. Please ensure 'models/YOLOPv2-main' exists.")

class PanopticEngine:
    def __init__(self, config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        weights = os.path.join(SCRIPT_DIR, "..", "..", "models", "yolopv2.pt")
        
        try:
            # Load TorchScript Model
            self.model = torch.jit.load(weights).to(self.device)
            self.model.eval()
            print(f"[SUCCESS] Full YOLOPv2 Panoptic Engine loaded: {weights}")
        except Exception as e:
            print(f"[ERROR] Failed to load YOLOPv2: {e}")
            sys.exit()

    def process(self, frame):
        # 1. Pre-processing (640x640)
        img0 = frame.copy()
        img = cv2.resize(img0, (640, 640))
        img = img[:, :, ::-1].transpose(2, 0, 1) # BGR to RGB, HWC to CHW
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).to(self.device).float()
        img /= 255.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # 2. Inference
        with torch.no_grad():
            [pred, anchor_grid], seg, ll = self.model(img)

        # 3. Post-processing
        # A. Object Detection
        # (YOLOPv2 uses a custom NMS logic similar to YOLOv5)
        # Note: split_for_trace_model is needed for TorchScript versions
        from utils.utils import split_for_trace_model
        pred = split_for_trace_model(pred, anchor_grid)
        det = non_max_suppression(pred, 0.35, 0.45)[0]
        
        detections = []
        if len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape).round()
            for *xyxy, conf, cls in reversed(det):
                detections.append({
                    "track_id": -1, # Tracker will update this
                    "box": [float(x) for x in xyxy],
                    "class_id": int(cls),
                    "conf": float(conf),
                    "label": "Vehicle" # YOLOPv2 is optimized for vehicles
                })

        # B. Drivable Area & Lanes
        da_seg_mask = driving_area_mask(seg)
        ll_seg_mask = lane_line_mask(ll)
        
        # Resize masks back to original frame size
        da_mask = cv2.resize(da_seg_mask, (img0.shape[1], img0.shape[0]), interpolation=cv2.INTER_NEAREST)
        ll_mask = cv2.resize(ll_seg_mask, (img0.shape[1], img0.shape[0]), interpolation=cv2.INTER_NEAREST)

        return {
            "detections": detections,
            "lane_mask": ll_mask,
            "drivable_area": da_mask
        }

    def get_lane_offset(self, lane_mask):
        """ Calculates center offset from the lane segmentation mask. """
        # Ensure mask is uint8 for OpenCV
        if lane_mask.dtype != np.uint8:
            lane_mask = (lane_mask * 255).astype(np.uint8) if lane_mask.max() <= 1.0 else lane_mask.astype(np.uint8)

        h, w = lane_mask.shape
        roi = lane_mask[int(h*0.7):, :] # Look at bottom 30%
        
        # Check if ROI has any detected pixels
        if np.sum(roi) == 0:
            return 0

        moments = cv2.moments(roi)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            return cx - (w // 2)
        return 0
