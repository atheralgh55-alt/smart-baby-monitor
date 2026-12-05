"""
Listen and print the sound label.

Run from the smart_baby_monitor folder:

    python crying_detection.py

Press Ctrl+C to stop.
"""

import time

from crying_module import audio_monitor

started, message = audio_monitor.start()
print(message)

if not started:
    raise SystemExit(1)

print("Listening. Press Ctrl+C to stop.")
print("A cry played on this laptop is read from the speakers.")
print("A real baby, or a phone next to the laptop, is read from the microphone.")

try:
    while True:
        state = audio_monitor.snapshot()

        if state.get("microphone_error"):
            print("Error:", state["microphone_error"])
            break

        event = state.get("event") or "STARTING"
        confidence = float(state.get("confidence") or 0)
        print(f"{event} | Confidence: {confidence:.0%}")
        time.sleep(1)

except KeyboardInterrupt:
    print()
    print("Stopping.")

finally:
    audio_monitor.stop()
    print("Microphone closed.")
