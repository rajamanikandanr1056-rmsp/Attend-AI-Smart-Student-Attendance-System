import cv2
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from services.eye_detector import EyeDetectorService
except ImportError:
    from eye_detector import EyeDetectorService

class BlinkDetectorService:
    """
    Blink Detection Service using Eye Aspect Ratio (EAR) temporal state transitions.
    Enforces OPEN -> CLOSED -> OPEN state sequence with configurable threshold,
    consecutive-frame debounce, and cooldown filtering.
    
    Note: This serves as a basic liveness verification module for attendance logging.
    It does not prevent all advanced photo/video spoofing attacks.
    """
    def __init__(self, ear_threshold=None, closed_threshold=0.22, open_threshold=0.25, consec_frames=2, cooldown_frames=5):
        if ear_threshold is not None:
            self.closed_threshold = ear_threshold
            self.open_threshold = max(open_threshold, ear_threshold + 0.03)
        else:
            self.closed_threshold = closed_threshold
            self.open_threshold = open_threshold

        self.ear_threshold = self.closed_threshold  # Compatibility alias
        self.consec_frames = consec_frames        # Require at least 2 consecutive closed frames
        self.cooldown_frames = cooldown_frames    # Cooldown frame count between valid blinks
        
        self.counter = 0            # Counter for consecutive closed frames
        self.cooldown_counter = 0   # Cooldown frame timer
        self.blink_count = 0        # Total valid blinks recorded
        self.eye_state = "OPEN"     # Current state ("OPEN", "CLOSED", "NO FACE")
        self.has_blinked = False    # Latched blink flag until explicit reset

    def update(self, avg_ear):
        """
        Updates temporal state machine with current frame's average EAR.
        Returns:
            dict: {
                "eye_state": str,
                "blink_count": int,
                "avg_ear": float,
                "is_new_blink": bool,
                "closed_frames": int
            }
        """
        is_new_blink = False

        if avg_ear is None:
            # Face lost or landmarks unavailable: reset frame counter
            self.counter = 0
            self.eye_state = "NO FACE"
            return {
                "eye_state": "NO FACE",
                "blink_count": self.blink_count,
                "avg_ear": 0.0,
                "is_new_blink": False,
                "closed_frames": 0
            }

        # Decrement cooldown counter if active
        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1

        # Evaluate current eye posture with hysteresis
        if avg_ear < self.closed_threshold:
            self.counter += 1
            self.eye_state = "CLOSED"
        elif avg_ear >= self.open_threshold:
            # Eyes have reopened above open_threshold
            # Check if eyes were CLOSED for at least 2 consecutive frames (OPEN -> CLOSED -> OPEN transition)
            if self.counter >= self.consec_frames and self.cooldown_counter == 0:
                self.blink_count += 1
                is_new_blink = True
                self.has_blinked = True
                self.cooldown_counter = self.cooldown_frames  # Activate cooldown
                print(f"[BLINK] Valid blink detected! Total: {self.blink_count} (Closed for {self.counter} frames)")

            self.counter = 0
            self.eye_state = "OPEN"

        return {
            "eye_state": self.eye_state,
            "blink_count": self.blink_count,
            "avg_ear": round(avg_ear, 3),
            "is_new_blink": is_new_blink,
            "has_blinked": self.has_blinked,
            "closed_frames": self.counter
        }

    def reset(self):
        """Resets blink counters and state."""
        self.counter = 0
        self.cooldown_counter = 0
        self.blink_count = 0
        self.eye_state = "OPEN"
        self.has_blinked = False

