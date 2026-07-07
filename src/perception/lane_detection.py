import cv2
import numpy as np
import yaml
from collections import deque

class LaneDetector:
    def __init__(self, config_path):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.width = self.config['camera']['width']
        self.height = self.config['camera']['height']
        self.limit = self.config['thresholds']['departure_pixel_limit']
        
        self.offset_history = deque(maxlen=10)
        self.slope_history = deque(maxlen=15)
        print(f"[INFO] Lane Detector Initialized with Smoothing Filter.")

    def get_roi(self, frame):
        mask = np.zeros_like(frame)
        polygon = np.array([[
            (int(self.width * 0.1), self.height), 
            (int(self.width * 0.9), self.height), 
            (int(self.width * 0.6), int(self.height * 0.6)),
            (int(self.width * 0.4), int(self.height * 0.6))
        ]], np.int32)
        cv2.fillPoly(mask, polygon, 255)
        return cv2.bitwise_and(frame, mask)

    def process_frame(self, frame):
        # 1. Color-Aware Perception
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_yellow = np.array([18, 94, 140])
        upper_yellow = np.array([48, 255, 255])
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        combined_edges = cv2.bitwise_or(edges, mask_yellow)
        roi = self.get_roi(combined_edges)
        
        lines = cv2.HoughLinesP(roi, 1, np.pi/180, 40, minLineLength=60, maxLineGap=150)
        
        left_pts, right_pts = [], []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                slope = (y2-y1)/(x2-x1) if x2!=x1 else 999
                if -2.0 < slope < -0.15: # Left Lane (Yellow)
                    left_pts.append((x1, y1)); left_pts.append((x2, y2))
                elif 0.15 < slope < 2.0: # Right Lane (White)
                    right_pts.append((x1, y1)); right_pts.append((x2, y2))

        # 2. Linear Tracking & Visualization
        h, w = frame.shape[:2]
        res_frame = frame.copy()
        horizon_y = int(h * 0.65)
        
        # Track Left (Green)
        left_x1, left_x2 = 0, 0
        if left_pts:
            [vx, vy, x, y] = cv2.fitLine(np.array(left_pts), cv2.DIST_L2, 0, 0.01, 0.01)
            vx, vy, x, y = float(vx[0]), float(vy[0]), float(x[0]), float(y[0])
            left_y1, left_y2 = h, horizon_y
            left_x1 = int(((left_y1 - y) * vx / vy) + x)
            left_x2 = int(((left_y2 - y) * vx / vy) + x)
            self.last_left = (left_x1, left_x2)
            cv2.line(res_frame, (left_x1, left_y1), (left_x2, left_y2), (0, 255, 0), 6)
        elif hasattr(self, 'last_left'):
            cv2.line(res_frame, (self.last_left[0], h), (self.last_left[1], horizon_y), (255, 0, 255), 3)
            left_x1, left_x2 = self.last_left

        # Track Right (Blue)
        right_x1, right_x2 = 0, 0
        if right_pts:
            [vx, vy, x, y] = cv2.fitLine(np.array(right_pts), cv2.DIST_L2, 0, 0.01, 0.01)
            vx, vy, x, y = float(vx[0]), float(vy[0]), float(x[0]), float(y[0])
            right_y1, right_y2 = h, horizon_y
            right_x1 = int(((right_y1 - y) * vx / vy) + x)
            right_x2 = int(((right_y2 - y) * vx / vy) + x)
            self.last_right = (right_x1, right_x2)
            cv2.line(res_frame, (right_x1, right_y1), (right_x2, right_y2), (255, 0, 0), 6)
        elif hasattr(self, 'last_right'):
            cv2.line(res_frame, (self.last_right[0], h), (self.last_right[1], horizon_y), (255, 0, 255), 3)
            right_x1, right_x2 = self.last_right

        # 3. Stable Centering & Curvature
        avg_slope = 0
        if (left_pts or hasattr(self, 'last_left')) and (right_pts or hasattr(self, 'last_right')):
            lx = left_x1 if left_pts else self.last_left[0]
            rx = right_x1 if right_pts else self.last_right[0]
            lane_center = (lx + rx) / 2
            
            # Simple slope estimation for curvature visual
            lx2 = left_x2 if left_pts else self.last_left[1]
            rx2 = right_x2 if right_pts else self.last_right[1]
            avg_slope = ( (lx2 - lx) + (rx2 - rx) ) / 250.0
        elif left_pts: lane_center = left_x1 + 320
        elif right_pts: lane_center = right_x1 - 320
        else: lane_center = w / 2

        curve_msg = "Straight"
        if avg_slope > 0.05: curve_msg = "Curving Right"
        elif avg_slope < -0.05: curve_msg = "Curving Left"

        offset = int(lane_center - (w / 2))
        return res_frame, offset, abs(offset) > 115, curve_msg, avg_slope