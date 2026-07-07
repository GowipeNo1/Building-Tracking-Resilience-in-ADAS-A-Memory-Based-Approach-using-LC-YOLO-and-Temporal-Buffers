import os
import sys
import cv2
import yaml
import time
import csv
import json
import numpy as np

# --- STEP 1: DYNAMIC PATH FIXING ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR) 
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR) 

# --- STEP 2: SECURE IMPORTS ---
try:
    from perception.lane_detection import LaneDetector
    from perception.obj_detector import ObjectDetector
    from perception.panoptic_engine import PanopticEngine
    from perception.bev_transform import BEVTransform
    from logic.visualizer_3d import AdvancedVisualizer
    from temporal.temporal_engine import TemporalEngine
    from planning.planning_core import PlanningCore
    print("[SUCCESS] All ADAS Modules (Layer 1-3) loaded correctly.")
except ImportError as e:
    print(f"[ERROR] Layer Integration Failure: {e}")
    sys.exit()

class ADASSystem:
    def __init__(self, config_path):
        # 1. Load Global Config
        if not os.path.exists(config_path):
            print(f"[ERROR] Config not found at: {config_path}")
            sys.exit()
            
        with open(config_path, 'r') as f:
            self.cfg = yaml.safe_load(f)
        
        # 2. Initialize 3-Layer Infrastructure
        self.use_yolop = self.cfg['models'].get('use_yolop', False)
        
        if self.use_yolop:
            self.panoptic_layer = PanopticEngine(self.cfg)
            print("[INFO] Panoptic Mode: Enabled (YOLOPv2 Infrastructure)")
        else:
            self.perception_layer = ObjectDetector(self.cfg) # Layer 1 (Legacy)
            
        # 3. Setup Video Source
        source_rel = self.cfg.get('camera', {}).get('video_path', 'assets/samples/test_video.mp4')
        source = os.path.join(SCRIPT_DIR, "..", source_rel)
        self.cap = cv2.VideoCapture(source)
        
        if not self.cap.isOpened():
            print(f"[ERROR] Could not open video: {source}")
            sys.exit()

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # 4. Initialize Mappers & Engines
        self.bev_mapper = BEVTransform(self.width, self.height)
        self.visualizer_3d = AdvancedVisualizer(self.width, self.height)
        self.lane_engine = LaneDetector(config_path)     # Layer 1 (Aux)
        self.temporal_layer = TemporalEngine()           # Layer 2
        self.planning_layer = PlanningCore(self.cfg)     # Layer 3

        # 5. Logger Setup
        self.log_file = os.path.join(SCRIPT_DIR, "..", "logs", "incident_log.csv")
        self.json_log = os.path.join(SCRIPT_DIR, "..", "logs", "telemetry.json")
        self.screenshot_dir = os.path.join(SCRIPT_DIR, "..", "logs", "screenshots")
        os.makedirs(self.screenshot_dir, exist_ok=True)
        
        # --- NEW: Video Recording Setup ---
        self.output_video_path = os.path.join(SCRIPT_DIR, "..", "logs", f"audit_session_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(self.output_video_path, fourcc, 20.0, (self.width, self.height))
        print(f"[INFO] Recording session to: {self.output_video_path}")
        
        # Initialize CSV if not exists
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Timestamp", "Type", "Offset", "Curve", "Nearest_Dist"])
        
        self.last_log_time = 0 

    def calculate_steering_angle(self, offset):
        """Calculates steering angle based on horizontal offset from lane center."""
        # We look at a point about 60% up the image (Look-ahead distance)
        look_ahead_distance = self.height * 0.6 
        # Angle in Radians: atan2(offset, distance)
        angle_rad = np.arctan2(offset, look_ahead_distance)
        angle_deg = np.degrees(angle_rad)
        return round(angle_deg, 2)

    def draw_ui(self, frame, steering_angle, ldw_alert, fcw_alert, curve_msg, offset, fps):
        """Creates a modern, neat automotive HUD."""
        h, w = self.height, self.width
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # 1. Glass Cockpit Header (Gradient effect)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 80), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Accent line
        cv2.line(frame, (0, 80), (w, 80), (0, 255, 0), 2)
        
        # 2. Status Data
        cv2.putText(frame, "ADAS SYSTEM ACTIVE", (25, 35), font, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, f"CURVE: {curve_msg.upper()}", (w // 2 - 120, 35), font, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"FPS: {int(fps)}", (w - 150, 35), font, 0.6, (0, 255, 255), 1)
        
        # 3. Telemetry Readouts
        cv2.putText(frame, f"OFFSET: {int(offset)}px", (25, 65), font, 0.5, (200, 200, 200), 1)
        latency = (1/fps)*1000 if fps > 0 else 0
        cv2.putText(frame, f"LATENCY: {latency:.1f}ms", (w - 150, 65), font, 0.5, (200, 200, 200), 1)

        # 4. Steering Gauge (Modern curved style)
        gauge_center_x = w // 2
        gauge_y = h - 70
        # Draw dynamic pointer
        pointer_x = int(gauge_center_x + (steering_angle * 4)) 
        color = (0, 255, 0) if abs(steering_angle) < 15 else (0, 165, 255)
        cv2.line(frame, (gauge_center_x, gauge_y), (pointer_x, gauge_y - 20), color, 3)
        cv2.circle(frame, (gauge_center_x, gauge_y), 5, (255, 255, 255), -1)
        cv2.putText(frame, f"STEER: {steering_angle} deg", (gauge_center_x - 65, h - 30), font, 0.5, (255, 255, 255), 1)

        # --- NEW: Debug Telemetry ---
        if hasattr(self, 'current_ttc') and self.current_ttc < 10:
            cv2.putText(frame, f"TTC: {self.current_ttc}s", (w // 2 - 40, h - 100), font, 0.8, (0, 0, 255), 2)
        
        # Dual-offset readouts
        cv_os = self.trad_offset if hasattr(self, 'trad_offset') else 0
        nr_os = self.neural_offset if hasattr(self, 'neural_offset') else 0
        cv2.putText(frame, f"CV_OS: {cv_os}px", (10, 100), font, 0.5, (0, 255, 0), 1)
        cv2.putText(frame, f"NR_OS: {nr_os}px", (10, 120), font, 0.5, (255, 255, 0), 1)

        # 5. Critical Alert Overlays
        if fcw_alert:
            cv2.rectangle(frame, (w//2-150, h//2-50), (w//2+150, h//2+50), (0,0,255), -1)
            cv2.putText(frame, "COLLISION ALERT", (w // 2 - 130, h // 2 + 10), font, 1.0, (255, 255, 255), 3)
        elif ldw_alert:
            cv2.rectangle(frame, (w//2-150, h//2+150), (w//2+150, h//2+220), (0,165,255), -1)
            cv2.putText(frame, "LANE DEPARTURE", (w // 2 - 120, h // 2 + 195), font, 0.8, (255, 255, 255), 2)

        # 6. BEV Mini-Map (Bottom Right)
        if hasattr(self, 'bev_preview'):
            mini_h, mini_w = 200, 150
            bev_mini = cv2.resize(self.bev_preview, (mini_w, mini_h))
            # Create semi-transparent overlay for mini-map
            x_pos, y_pos = w - mini_w - 20, h - mini_h - 20
            frame[y_pos:y_pos+mini_h, x_pos:x_pos+mini_w] = cv2.addWeighted(
                frame[y_pos:y_pos+mini_h, x_pos:x_pos+mini_w], 0.3, bev_mini, 0.7, 0
            )
            cv2.rectangle(frame, (x_pos, y_pos), (x_pos+mini_w, y_pos+mini_h), (255, 255, 255), 1)
            cv2.putText(frame, "TOP-DOWN BEV", (x_pos + 10, y_pos - 10), font, 0.4, (255, 255, 255), 1)

        return frame

    def log_incident(self, alert_type, frame, offset, curve, dist=None):
        """Saves telemetry data and a screenshot when a safety limit is breached."""
        current_time = time.time()
        if current_time - self.last_log_time > 3: # 3-second cooldown
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            img_path = os.path.join(self.screenshot_dir, f"{alert_type}_{timestamp}.jpg")
            cv2.imwrite(img_path, frame)
            
            telemetry = {
                "timestamp": timestamp,
                "type": alert_type,
                "offset": round(offset, 2),
                "curve": curve,
                "nearest_dist": round(dist, 2) if dist is not None else None
            }

            # 1. Save to CSV
            with open(self.log_file, 'a', newline='') as f:
                writer = csv.writer(f)
                dist_str = f"{dist:.1f}" if dist is not None else "N/A"
                writer.writerow([timestamp, alert_type, f"{offset:.1f}", curve, dist_str])
            
            # 2. Save to JSON (Append to list)
            log_data = []
            if os.path.exists(self.json_log):
                try:
                    with open(self.json_log, 'r') as f:
                        log_data = json.load(f)
                except: log_data = []
            
            log_data.append(telemetry)
            with open(self.json_log, 'w') as f:
                json.dump(log_data, f, indent=4)

            print(f"[LOG] {alert_type} Recorded: {timestamp}")
            self.last_log_time = current_time

    def run(self):
        print("--- ADAS RUNNING: Press 'q' to stop ---")
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Loop video
                continue

            # --- OPTIONAL: Occlusion Simulator (For debugging tracking) ---
            h, w = frame.shape[:2]
            if hasattr(self, 'frame_count'): self.frame_count += 1
            else: self.frame_count = 0
            
            if 150 < (self.frame_count % 300) < 200:
                # Blackout right side to test occlusion tracking
                cv2.rectangle(frame, (w // 2, h // 2), (w, h), (0, 0, 0), -1)
                cv2.putText(frame, "SIMULATED OCCLUSION ACTIVE", (w // 2 + 50, h // 2 + 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # --- LAYER 1: PERCEPTION ---
            if self.use_yolop:
                panoptic_data = self.panoptic_layer.process(frame)
                resilient_detections = panoptic_data['detections']
                lane_mask = panoptic_data['lane_mask']
                drivable_area = panoptic_data['drivable_area']
                
                # Merge YOLOPv2 lane data with traditional detector for resilience
                self.neural_offset = self.panoptic_layer.get_lane_offset(lane_mask)
                # Use lane_frame for the direct debug lines
                lane_frame, self.trad_offset, ldw_alert, curve_msg, slope = self.lane_engine.process_frame(frame)
                offset = (self.neural_offset + self.trad_offset) / 2
                # Use the processed lane_frame for the rest of the pipeline
                frame = lane_frame 
            else:
                lane_frame, offset, ldw_alert, curve_msg, slope = self.lane_engine.process_frame(frame)
                frame = lane_frame
                resilient_detections = self.perception_layer.process_frame(frame)
                drivable_area = None
            
            # --- LAYER 2: TEMPORAL INTELLIGENCE ---
            # Memory-based stabilization & dropout recovery
            resilient_detections = self.temporal_layer.update(resilient_detections)

            # --- LAYER 3: PLANNING & GOVERNORS ---
            # Safety checks and steering correction
            planning_output = self.planning_layer.process(resilient_detections, 
                                                         {"lateral_offset": offset, "curvature": slope})
            
            steering_angle = planning_output['steering_suggestion']
            alerts = planning_output['alerts']
            danger_level = planning_output['danger_level']
            self.current_ttc = planning_output['ttc_min']

            # D. RENDERING & LOGGING
            fcw_alert = any(a['type'] == 'FCW' for a in alerts)
            ldw_alert = any(a['type'] == 'LDW' for a in alerts)
            
            nearest_dist = 999.0
            
            calib = self.cfg.get('calibration', {})
            focal = calib.get('focal_length', 950)
            real_h = calib.get('avg_car_height', 1.5)

            for det in resilient_detections:
                x1, y1, x2, y2 = map(int, det['box'])
                pixel_h = y2 - y1
                dist = (real_h * focal) / pixel_h if pixel_h > 0 else 0
                nearest_dist = min(nearest_dist, dist)
                
                # Visual feedback for Temporal Layer (Phantom vs Real)
                color = (0, 0, 255) if dist < 10 else (255, 200, 0)
                if det.get('is_phantom'):
                    color = (255, 0, 255) # Magenta for recovered/predicted objects
                    label_prefix = "[PREDICTED]"
                else:
                    label_prefix = ""

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label_prefix} {det['label']} {dist:.1f}m", (x1, y1-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                # Draw Historical Trail (Temporal Layer Visualization)
                history = det.get('history', [])
                if len(history) > 1:
                    points = [tuple(map(int, p)) for p in history]
                    for i in range(1, len(points)):
                        cv2.line(frame, points[i - 1], points[i], (0, 255, 255), 1)

            if ldw_alert: self.log_incident("LDW", frame, offset, curve_msg)
            if fcw_alert: self.log_incident("FCW", frame, offset, curve_msg, nearest_dist)

            # --- NEW: Calculate FPS ---
            current_time = time.time()
            fps = 1 / (current_time - self.last_frame_time) if hasattr(self, 'last_frame_time') else 30
            self.last_frame_time = current_time


            # --- LAYER 4: ADVANCED VISUALIZATION (INSANE DEMO) ---
            # 1. Safe Driving Zone (Geometric Lockdown)
            if self.use_yolop and drivable_area is not None:
                # Create a geometric mask from tracked lines for 100% accuracy
                geo_mask = np.zeros_like(drivable_area)
                try:
                    # Construct trapezoid from self.lane_engine.last_left/right
                    ll = self.lane_engine.last_left
                    rr = self.lane_engine.last_right
                    h, w = frame.shape[:2]
                    pts = np.array([[(ll[0], h), (rr[0], h), (rr[1], int(h*0.6)), (ll[1], int(h*0.6))]], np.int32)
                    cv2.fillPoly(geo_mask, pts, 255)
                    # Clip neural mesh with geometric truth
                    drivable_area = cv2.bitwise_and(drivable_area, geo_mask)
                except: pass
                frame = self.visualizer_3d.draw_safe_zone(frame, drivable_area)
            
            # 2. Steering Corridor (Multi-zone safety path)
            frame = self.visualizer_3d.draw_steering_corridor(frame, steering_angle, danger_level)
            
            # 3. Dynamic Driving Ribbon (Planned path - Neon)
            frame = self.visualizer_3d.draw_driving_ribbon(frame, steering_angle, fcw_alert)
            
            # 4. Future Steering Path (Dashed prediction)
            frame = self.visualizer_3d.draw_future_path(frame, steering_angle)

            # --- HUD RENDERING & LOGGING ---
            frame = self.draw_ui(frame, steering_angle, ldw_alert, fcw_alert, curve_msg, offset, fps)

            # Save to Audit Log
            self.video_writer.write(frame)

            cv2.imshow("ADAS | Temporal Resilience Core v2026", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        self.video_writer.release()
        cv2.destroyAllWindows()
        print(f"[SUCCESS] Audit session saved: {self.output_video_path}")

if __name__ == "__main__":
    # Ensure correct relative path to config
    CONFIG_PATH = os.path.join(SCRIPT_DIR, "..", "configs", "model_cfg.yaml")
    adas = ADASSystem(CONFIG_PATH)
    adas.run()