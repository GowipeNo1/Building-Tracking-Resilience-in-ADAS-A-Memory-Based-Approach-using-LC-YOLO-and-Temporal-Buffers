import cv2
import numpy as np

# Assuming winsound or pygame is imported for audio alert
try:
    import winsound
except ImportError:
    try:
        import pygame
        pygame.mixer.init()
        sound = pygame.mixer.Sound("beep.wav")  # Ensure you have a beep.wav file
    except ImportError:
        sound_playback_available = False
else:
    sound_playback_available = True

class LaneDetector:
    def __init__(self, config):
        self.config = config
        self.limit = config['threshold']  # already from config
        self.warning_counter = 0
        self.warning_side = None
        self.blink_state = False
        self.frame_counter = 0

    def process_frame(self, frame, lanes, lateral_offset):
        """
        Process the frame to detect lane departure and add warnings.

        :param frame: The input frame.
        :param lanes: Detected lanes in the frame (assumed as list of points).
        :param lateral_offset: Computed lateral offset (in pixels).
        :return: Updated frame with warning overlay.
        """
        self.frame_counter += 1

        # Warning Logic
        if lateral_offset < -self.limit:
            current_side = 'LEFT'
        elif lateral_offset > self.limit:
            current_side = 'RIGHT'
        else:
            current_side = None

        # Add Hysteresis (avoid flickering warnings)
        if current_side and current_side == self.warning_side:
            self.warning_counter += 1
        else:
            self.warning_counter = 0
            self.warning_side = current_side

        # Visual Warning Overlay
        overlay = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        status_text = 'STATUS: ACTIVE'
        warning_text = ''

        if self.warning_counter >= 5:
            if sound_playback_available:
                if 'winsound' in globals():
                    winsound.Beep(1000, 250)  # Frequency 1000 Hz, duration 250 ms
                else:
                    sound.play()

            if self.warning_side == 'LEFT':
                color = (0, 0, 255)  # RED for LEFT
                warning_text = "⚠ LANE DEPARTURE LEFT"
            elif self.warning_side == 'RIGHT':
                color = (0, 0, 255)  # RED for RIGHT
                warning_text = "⚠ LANE DEPARTURE RIGHT"

            status_text = 'STATUS: WARNING'
            cv2.rectangle(overlay, (10, frame.shape[0] - 100), (360, frame.shape[0] - 20),
                          color, -1)  # Semi-transparent rectangle behind warning text

        else:
            color = (255, 255, 0)  # CYAN for SAFE lanes
            self.warning_side = None

        # Draw detected lanes with appropriate color
        if lanes is not None:
            lane_color = color if lateral_offset < -self.limit or lateral_offset > self.limit else (255, 255, 0)
            cv2.polylines(frame, [np.array(lanes)], False, lane_color, thickness=10)

        # Apply overlay for blinking effect
        alpha = 0.5 if self.frame_counter % 10 < 5 and warning_text else 1.0
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Status text with appropriate color
        status_color = (0, 255, 0) if self.warning_side is None else (0, 0, 255)
        cv2.putText(frame, status_text, (10, frame.shape[0] - 60), font, 1.5, status_color, 3)

        # Warning text with appropriate color
        if warning_text:
            cv2.putText(frame, warning_text, (10, frame.shape[0] - 20), font, 1.5, color, 3)

        return frame