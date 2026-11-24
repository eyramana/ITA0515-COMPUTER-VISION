import cv2
import numpy as np

class TrafficSignalDetector:
    """
    Traffic signal state analyzer and stop line crossing verification engine.
    Tracks RED, YELLOW, or GREEN states from detected traffic light ROIs with temporal smoothing,
    or enforces simulated / user-configured signal states.
    
    Prevents false positives by:
    1. Temporal State Filtering: Requires consistent color detection across frames before switching state.
    2. Motion & Origin Verification: Only vehicles tracked approaching from BEFORE the stop line
       and actively crossing past it with forward speed (>= 2.0 px/f) can trigger a violation.
    3. Stationary Jitter Immunity: Stopped vehicles at the stop line whose bounding boxes oscillate
       do NOT trigger false crossing events.
    """
    def __init__(self, mode='AUTO'):
        self.mode = mode
        self.current_state = 'RED'  # 'RED', 'YELLOW', 'GREEN'
        self.stop_line_ratio = 0.65 # Fraction of frame height (0.1 to 0.95)
        self.state_history = []
        self.min_state_frames = 3

    def set_stop_line(self, y_ratio):
        self.stop_line_ratio = max(0.1, min(0.95, float(y_ratio)))

    def set_signal_state(self, state):
        if state in ['RED', 'YELLOW', 'GREEN']:
            self.current_state = state
            self.state_history.clear()

    def detect_state_from_roi(self, signal_roi):
        """
        Analyzes HSV color dominance inside detected traffic light region.
        Applies temporal voting to prevent light flicker.
        """
        if signal_roi is None or signal_roi.size == 0:
            return self.current_state

        hsv = cv2.cvtColor(signal_roi, cv2.COLOR_BGR2HSV)
        
        # Red spans 0-10 and 165-180 in HSV
        red_mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([165, 100, 100]), np.array([180, 255, 255]))
        red_mask = red_mask1 | red_mask2
        
        # Yellow spans 15-35
        yellow_mask = cv2.inRange(hsv, np.array([15, 100, 100]), np.array([35, 255, 255]))
        
        # Green spans 40-85
        green_mask = cv2.inRange(hsv, np.array([40, 70, 70]), np.array([85, 255, 255]))
        
        red_pixels = cv2.countNonZero(red_mask)
        yellow_pixels = cv2.countNonZero(yellow_mask)
        green_pixels = cv2.countNonZero(green_mask)

        detected = None
        max_pixels = max(red_pixels, yellow_pixels, green_pixels)
        if max_pixels > 20:
            if max_pixels == red_pixels and red_pixels >= 1.2 * max(yellow_pixels, green_pixels):
                detected = 'RED'
            elif max_pixels == green_pixels and green_pixels >= 1.2 * max(red_pixels, yellow_pixels):
                detected = 'GREEN'
            elif max_pixels == yellow_pixels and yellow_pixels >= 1.2 * max(red_pixels, green_pixels):
                detected = 'YELLOW'

        if detected:
            self.state_history.append(detected)
            if len(self.state_history) > self.min_state_frames:
                self.state_history.pop(0)

            # Require consensus
            if len(self.state_history) == self.min_state_frames and len(set(self.state_history)) == 1:
                self.current_state = self.state_history[0]

        return self.current_state

    def check_stop_line_violation(self, prev_bottom_y, current_bottom_y, frame_height, speed=2.0, initial_y=None):
        """
        Checks if vehicle crossed the stop line while the signal is RED.
        Enforces:
        - Confirmed RED signal state.
        - Vehicle was initially positioned before the stop line (not started after it).
        - Transition across stop line: prev_bottom_y <= stop_line_y and current_bottom_y > stop_line_y.
        - Forward speed >= 1.5 px/frame to reject stationary oscillation.
        """
        stop_line_y = int(frame_height * self.stop_line_ratio)
        if self.current_state != 'RED':
            return False

        if initial_y is not None and initial_y > stop_line_y:
            # Vehicle entered the video feed already past the stop line
            return False

        if speed < 1.5:
            # Stationary vehicle jittering at the line
            return False

        # Directional crossing: downwards across line
        if prev_bottom_y <= stop_line_y < current_bottom_y:
            return True

        return False
