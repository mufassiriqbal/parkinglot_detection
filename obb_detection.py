import os

import cv2
from ultralytics import YOLO

# Replace with your camera's RTSP URL (or 0 for a webcam)
SOURCE = os.environ.get("PARKING_RTSP_URL", "0")
if SOURCE.isdecimal():
    SOURCE = int(SOURCE)

MODEL_NAME = "yolo26n-obb.pt"  # pretrained, downloads automatically
IMGSZ = 640
CONF = 0.3


def main() -> None:
    model = YOLO(MODEL_NAME)

    # Pick only the vehicle classes by name, so this works whatever the ids are
    vehicle_ids = [i for i, name in model.names.items() if "vehicle" in name.lower()]
    print("Vehicle classes:", [model.names[i] for i in vehicle_ids])

    cap = cv2.VideoCapture(SOURCE, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep frames fresh
    if not cap.isOpened():
        raise RuntimeError("Could not open the stream. Check the URL, login, and network.")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame not received, reconnecting...")
            cap.release()
            cap = cv2.VideoCapture(SOURCE, cv2.CAP_FFMPEG)
            continue

        result = model.predict(
            frame, imgsz=IMGSZ, conf=CONF, classes=vehicle_ids, verbose=False
        )[0]

        annotated = result.plot()
        count = len(result.obb) if result.obb is not None else 0
        cv2.putText(annotated, f"Vehicles: {count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        cv2.imshow("CCTV - YOLO26l OBB", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()