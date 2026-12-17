import os

import cv2
import numpy as np
from ultralytics import YOLO

SOURCE = os.environ.get("PARKING_RTSP_URL", "0")
if SOURCE.isdecimal():
    SOURCE = int(SOURCE)
MODEL_PATH = "yolo26x-sem.pt"                        # downloads on first run
IMGSZ = 640
ALPHA = 0.5                                          # overlay strength


def main() -> None:
    model = YOLO(MODEL_PATH)
    num_classes = len(model.names)

    # One fixed color per class, in BGR for OpenCV
    rng = np.random.default_rng(42)
    palette = rng.integers(0, 255, size=(num_classes, 3), dtype=np.uint8)

    print("Classes:")
    for idx, name in model.names.items():
        print(f"  {idx}: {name}")

    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open stream: {SOURCE}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(frame, imgsz=IMGSZ, verbose=False)
        mask = results[0].semantic_mask.data.cpu().numpy().astype(np.int32)

        h, w = frame.shape[:2]
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)

        mask[mask >= num_classes] = 0  # guard against out-of-range IDs
        color_mask = palette[mask]
        overlay = cv2.addWeighted(frame, 1 - ALPHA, color_mask, ALPHA, 0)

        cv2.imshow("Semantic segmentation", overlay)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()