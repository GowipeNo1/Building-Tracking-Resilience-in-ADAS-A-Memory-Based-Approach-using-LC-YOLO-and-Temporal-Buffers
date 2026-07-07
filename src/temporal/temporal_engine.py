import numpy as np
from collections import deque
from logic.path_predictor import PathPredictor

class TemporalEngine:
    def __init__(self, history_limit=15, dropout_threshold=5):
        """
        Layer 2: Temporal Intelligence Layer
        Handles recursive memory, dropout recovery, and stabilization.
        """
        self.history_limit = history_limit
        self.dropout_threshold = dropout_threshold # Max frames to keep an object alive after losing detection
        self.active_tracks = {} # {track_id: {"history": deque, "label": str, "frames_since_seen": int, "box": list}}
        self.path_predictor = PathPredictor(history_limit=history_limit)

    def update(self, detections):
        """
        Updates the temporal mesh with new detections and recovers dropped tracks.
        """
        current_ids = set()
        
        # 1. Update with fresh detections
        for det in detections:
            track_id = det['track_id']
            if track_id == -1:
                continue
                
            current_ids.add(track_id)
            
            if track_id not in self.active_tracks:
                self.active_tracks[track_id] = {
                    "history": deque(maxlen=self.history_limit),
                    "label": det['label'],
                    "class_id": det['class_id'],
                    "frames_since_seen": 0,
                    "box": det['box'],
                    "conf": det['conf']
                }
            
            # Update history and reset dropout counter
            self.active_tracks[track_id]["history"].append(det['center'])
            self.active_tracks[track_id]["frames_since_seen"] = 0
            self.active_tracks[track_id]["box"] = det['box']
            self.active_tracks[track_id]["conf"] = det['conf']

        # 2. Dropout Recovery (Recursive Memory)
        # Identify tracks that were lost in this frame but haven't exceeded the threshold
        all_ids = list(self.active_tracks.keys())
        for track_id in all_ids:
            if track_id not in current_ids:
                self.active_tracks[track_id]["frames_since_seen"] += 1
                
                if self.active_tracks[track_id]["frames_since_seen"] <= self.dropout_threshold:
                    # Recover: Predict next position using Temporal Intelligence
                    history = list(self.active_tracks[track_id]["history"])
                    predictions = self.path_predictor.predict(history)
                    
                    if predictions:
                        next_pos = predictions[0] # Take the immediate next prediction
                        
                        # Calculate box shift based on centroid movement
                        old_cx, old_cy = history[-1]
                        dx = next_pos[0] - old_cx
                        dy = next_pos[1] - old_cy
                        
                        old_box = self.active_tracks[track_id]["box"]
                        new_box = [old_box[0] + dx, old_box[1] + dy, old_box[2] + dx, old_box[3] + dy]
                        
                        # Update state with "Phantom" detection
                        self.active_tracks[track_id]["history"].append(next_pos)
                        self.active_tracks[track_id]["box"] = new_box
                        self.active_tracks[track_id]["is_phantom"] = True
                    else:
                        self.active_tracks[track_id]["is_phantom"] = False
                else:
                    # Permanent Dropout: Remove from active tracks
                    del self.active_tracks[track_id]

        # 3. Consolidate Results for Layer 3
        resilient_detections = []
        for track_id, data in self.active_tracks.items():
            resilient_detections.append({
                "track_id": track_id,
                "label": data["label"],
                "class_id": data["class_id"],
                "box": data["box"],
                "center": data["history"][-1],
                "history": list(data["history"]),
                "conf": data["conf"],
                "is_phantom": data.get("is_phantom", False),
                "persistence": 1.0 - (data["frames_since_seen"] / (self.dropout_threshold + 1))
            })
            
        return resilient_detections
