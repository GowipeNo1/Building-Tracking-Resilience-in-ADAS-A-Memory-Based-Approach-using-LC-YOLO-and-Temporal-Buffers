import numpy as np

class PlanningCore:
    def __init__(self, config):
        self.config = config
        self.fps = config.get('camera', {}).get('fps', 30)
        self.history_buffer = {} # {track_id: [areas]}
        
    def estimate_ttc(self, track_id, current_area):
        """
        Estimates Time-to-Collision using area expansion rate (Divergence).
        TTC = Area / (dArea/dt)
        """
        if track_id not in self.history_buffer:
            self.history_buffer[track_id] = []
        
        self.history_buffer[track_id].append(current_area)
        if len(self.history_buffer[track_id]) < 5:
            return 99.0 # Not enough data
            
        # Calculate rate of change (delta area)
        recent_history = self.history_buffer[track_id][-5:]
        delta_area = recent_history[-1] - recent_history[0]
        
        if delta_area <= 0:
            return 99.0 # Moving away or stable
            
        # TTC estimation in seconds
        # dt = 5 frames / fps
        dt = 5 / self.fps
        area_expansion_rate = delta_area / dt
        ttc = current_area / area_expansion_rate
        return round(ttc, 2)

    def process(self, resilient_detections, lane_data):
        alerts = []
        danger_level = 0 # 0:Safe, 1:Caution, 2:Danger
        
        # 1. Advanced FCW with TTC (Time-To-Collision)
        for det in resilient_detections:
            box = det['box']
            area = (box[2] - box[0]) * (box[3] - box[1])
            ttc = self.estimate_ttc(det['track_id'], area)
            
            # 2.5 second rule for caution, 1.2s for danger
            if ttc < 2.5: 
                danger_level = max(danger_level, 2 if ttc < 1.2 else 1)
                alerts.append({
                    "type": "FCW",
                    "level": "CRITICAL" if ttc < 1.2 else "WARNING",
                    "ttc": ttc,
                    "message": f"COLLISION IN {ttc}s"
                })

        # 2. Advanced LDW (Lane Departure Warning)
        offset = abs(lane_data.get('lateral_offset', 0))
        if offset > 60:
            danger_level = max(danger_level, 1)
            alerts.append({"type": "LDW", "level": "WARNING", "message": "LANE DRIFT"})

        # 3. Dynamic Steering Logic (Anticipatory)
        # Combine current offset (P-control) with curvature anticipation
        steering_suggestion = lane_data.get('lateral_offset', 0) * 0.04
        curvature = lane_data.get('curvature', 0)
        steering_suggestion += curvature * 15.0 

        return {
            "alerts": alerts,
            "steering_suggestion": round(steering_suggestion, 2),
            "danger_level": danger_level,
            "ttc_min": min([a.get('ttc', 99) for a in alerts]) if alerts else 99
        }
