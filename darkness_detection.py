import cv2
import numpy as np
import time

# Open laptop camera
cap = cv2.VideoCapture(0)

# Darkness threshold
threshold = 65

# Darkness duration settings
dark_start_time = None
dark_duration = 3

if not cap.isOpened():
    print("Error: Camera could not be opened.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame.")
        break

    # Convert frame to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Calculate average brightness
    brightness = np.mean(gray)

    # Detect darkness with a 3-second delay
    if brightness < threshold:
        if dark_start_time is None:
            dark_start_time = time.time()

        elapsed_time = time.time() - dark_start_time

        if elapsed_time >= dark_duration:
            status = "DARK ALERT"
            color = (0, 0, 255)
        else:
            status = "WAITING"
            color = (0, 255, 255)

    else:
        dark_start_time = None
        status = "NORMAL"
        color = (0, 255, 0)

    # Display status and brightness
    cv2.putText(frame, f"Status: {status}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.putText(frame, f"Brightness: {brightness:.2f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Darkness Detection", frame)

    # Press Q to close
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
