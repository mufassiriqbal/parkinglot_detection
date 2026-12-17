import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import time
import cv2
from ultralytics import YOLO

SOURCE = os.environ.get("PARKING_RTSP_URL", "0")
if SOURCE.isdecimal():
    SOURCE = int(SOURCE)
model = YOLO("models/parking_lot_best.pt")  

def open_stream():
    cap = cv2.VideoCapture(SOURCE, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap if cap.isOpened() else None

cap = open_stream()
if cap is None:
    raise RuntimeError("Could not open the CCTV stream. Test the URL in VLC first.")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Stream lost. Reconnecting...")
        cap.release()
        time.sleep(2)
        cap = open_stream()
        continue

    results = model(frame, device=0, conf=0.3, imgsz=640, verbose=False)
    annotated = results[0].plot()


    # Count free slots in this frame
    free_car = free_bike = 0
    for box in results[0].boxes:
        name = model.names[int(box.cls[0])]
        if name == "free_car_slot":
            free_car += 1
        elif name == "free_bike_slot":
            free_bike += 1

    cv2.putText(annotated, f"Free car slots: {free_car}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,100, 255), 2)
    cv2.putText(annotated, f"Free bike slots: {free_bike}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 155, 255), 2)

    cv2.imshow("Custom Parking", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()