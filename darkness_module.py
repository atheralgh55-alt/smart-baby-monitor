import cv2
import numpy as np
import time

threshold = 65
dark_duration = 3
dark_start_time = None

def detect_darkness(frame):
    global dark_start_time

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))

    if brightness < threshold:
        if dark_start_time is None:
            dark_start_time = time.monotonic()

        elapsed_time = time.monotonic() - dark_start_time

        if elapsed_time >= dark_duration:
            status = "DARK ALERT"
        else:
            status = "WAITING"
    else:
        dark_start_time = None
        status = "NORMAL"

    return {
        "status": status,
        "brightness": round(brightness, 2)
    }
