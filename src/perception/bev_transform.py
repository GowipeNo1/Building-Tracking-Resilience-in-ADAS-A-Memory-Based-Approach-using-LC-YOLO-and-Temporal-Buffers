import cv2
import numpy as np

class BEVTransform:
    def __init__(self, width=1280, height=720):
        """
        Calculates the Bird's Eye View (BEV) transformation.
        Converts perspective driving view into a top-down planar view.
        """
        self.width = width
        self.height = height
        
        # Define Source Points (Optimized for highway perspective)
        src = np.float32([
            [int(width * 0.43), int(height * 0.65)], # Slightly wider top-left
            [int(width * 0.57), int(height * 0.65)], # Slightly wider top-right
            [int(width * 0.98), height],             # Wider bottom-right
            [int(width * 0.02), height]              # Wider bottom-left
        ])
        
        # Define Destination Points (Rectangle in top-down view)
        dst = np.float32([
            [int(width * 0.25), 0],
            [int(width * 0.75), 0],
            [int(width * 0.75), height],
            [int(width * 0.25), height]
        ])
        
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.Minv = cv2.getPerspectiveTransform(dst, src)

    def transform(self, frame):
        """ Applies the Warp Perspective to create the BEV. """
        return cv2.warpPerspective(frame, self.M, (self.width, self.height), flags=cv2.INTER_LINEAR)

    def inverse_transform(self, bev_frame):
        """ Projects BEV data back onto the original perspective frame. """
        return cv2.warpPerspective(bev_frame, self.Minv, (self.width, self.height), flags=cv2.INTER_LINEAR)

    def draw_roi(self, frame):
        """ Visualizes the BEV source area on the original frame for calibration. """
        pts = np.array([
            [int(self.width * 0.45), int(self.height * 0.65)],
            [int(self.width * 0.55), int(self.height * 0.65)],
            [int(self.width * 0.95), self.height],
            [int(self.width * 0.05), self.height]
        ], np.int32)
        return cv2.polylines(frame, [pts], True, (0, 255, 255), 2)
