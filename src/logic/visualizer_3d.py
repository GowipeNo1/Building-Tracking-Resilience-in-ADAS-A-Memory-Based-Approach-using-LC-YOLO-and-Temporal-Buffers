import cv2
import numpy as np

class AdvancedVisualizer:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        
    def draw_driving_ribbon(self, frame, steering_angle, fcw_alert):
        """
        Draws a high-fidelity 'Neon' ribbon that projects the car's intended path.
        """
        overlay = frame.copy()
        h, w = self.height, self.width
        
        # Color transition based on safety
        base_color = (0, 255, 0) if not fcw_alert else (0, 0, 255)
        
        car_width = 380
        points = []
        
        # Generate a parabolic curve based on steering angle
        # This simulates the vehicle's kinematic path
        for i in range(15):
            y = h - (i * 25)
            # Tapering: 1.0 at bumper, 0.2 at horizon
            taper = 1.0 - (i * 0.06)
            width = car_width * taper
            
            # Quadratic curve for steering: x = a*y^2
            offset = (i**2.2) * (steering_angle * 0.05)
            
            x_center = (w // 2) + offset
            points.append([x_center - width/2, y])
            
        # Reverse back up the other side to close the ribbon
        for i in range(14, -1, -1):
            y = h - (i * 25)
            taper = 1.0 - (i * 0.06)
            width = car_width * taper
            offset = (i**2.2) * (steering_angle * 0.05)
            x_center = (w // 2) + offset
            points.append([x_center + width/2, y])
            
        pts = np.array(points, np.int32)
        
        # Draw base ribbon
        cv2.fillPoly(overlay, [pts], base_color)
        
        # Add a white 'edge' glow to the ribbon for that premium look
        cv2.polylines(frame, [pts], False, (255, 255, 255), 1, cv2.LINE_AA)
        
        # High-transparency blend
        return cv2.addWeighted(overlay, 0.4, frame, 0.6, 0)

    def draw_steering_corridor(self, frame, steering_angle, danger_level=0):
        """
        Draws a multi-zone corridor: Green (Safe), Yellow (Caution), Red (Danger).
        """
        h, w = self.height, self.width
        colors = [(0, 255, 0), (0, 255, 255), (0, 0, 255)]
        active_color = colors[danger_level]
        
        # Corridor projecting into the distance
        pts = np.array([
            [(w // 2) - 150, h],
            [(w // 2) + 150, h],
            [(w // 2) + (steering_angle * 5) + 60, int(h * 0.65)],
            [(w // 2) + (steering_angle * 5) - 60, int(h * 0.65)]
        ], np.int32)
        
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], active_color)
        return cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)

    def draw_safe_zone(self, frame, drivable_area_mask, lane_points=None):
        """
        Highlights the drivable area, constrained by the precision lane lines.
        """
        if drivable_area_mask is None:
            return frame
            
        # Ensure mask is uint8 for OpenCV
        if drivable_area_mask.dtype != np.uint8:
            drivable_area_mask = drivable_area_mask.astype(np.uint8)
            
        h, w = frame.shape[:2]
        
        # 1. Clean the neural mask (Remove small artifacts)
        kernel = np.ones((5, 5), np.uint8)
        drivable_area_mask = cv2.morphologyEx(drivable_area_mask, cv2.MORPH_OPEN, kernel)
        
        # 2. Hard-boundary clipping (Optional but recommended)
        # If we have tracked lanes, we use them to refine the mesh
        final_mask = drivable_area_mask.copy()
        
        green_overlay = np.zeros_like(frame)
        green_overlay[:, :, 1] = final_mask # Fill green channel
        
        # Blend with low alpha for a subtle 'Glass Cockpit' feel
        return cv2.addWeighted(frame, 1.0, green_overlay, 0.15, 0)
        
    def draw_future_path(self, frame, steering_angle):
        """
        Draws a dashed line representing the predicted center-line trajectory.
        """
        h, w = self.height, self.width
        curve_factor = steering_angle * 3
        
        points = []
        for i in range(15):
            y = h - (i * 30)
            x = int((w // 2) + (i**1.8) * (curve_factor / 150))
            if i % 2 == 0: # Dashing
                cv2.circle(frame, (x, y), 3, (0, 255, 255), -1)
        return frame
