"""
Save frames from the car's camera, for calibration. Only reads the video: it
sends nothing to the car.

    1. Connect the computer to the car's WiFi (close other programs that use the car).
    2. python tools/grab_frame.py            (or: python tools/grab_frame.py my_name)
    3. A window shows the live picture. Press SPACE to save a frame, ESC to quit.

Frames are saved at the camera's own size in output/calibration/.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"
OUT_DIR = Path(__file__).resolve().parents[1] / "output" / "calibration"


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "frame"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(RTSP_URL)
    if not cap.isOpened():
        print(f"Could not open {RTSP_URL}. Is the computer on the car's WiFi?")
        return
    print("SPACE = save a frame, ESC = quit")
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("No frame from the camera; trying again...")
            time.sleep(0.5)
            continue
        shown = frame.copy()
        cv2.putText(shown, f"{frame.shape[1]}x{frame.shape[0]}  SPACE save, ESC quit  (saved {saved})",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("car camera", shown)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == 32:
            path = OUT_DIR / f"{name}_{time.strftime('%H%M%S')}_{saved}.png"
            # cv2.imwrite fails silently on non-ASCII paths on Windows: encode here, write with Python.
            ok, png = cv2.imencode(".png", frame)
            if not ok:
                print("Could not encode the frame; not saved.")
                continue
            path.write_bytes(png.tobytes())
            saved += 1
            print(f"saved {path} ({frame.shape[1]}x{frame.shape[0]})")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
