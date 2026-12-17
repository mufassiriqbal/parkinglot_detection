import cv2
from ultralytics import YOLO

MODEL_NAME = "yolo26n-pose.pt"  # pretrained, downloads automatically
CAMERA_INDEX = 0                # 0 = default webcam
IMGSZ = 640
CONF = 0.4


def main() -> None:
    model = YOLO(MODEL_NAME)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError("Could not open the webcam.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = model.predict(frame, imgsz=IMGSZ, conf=CONF, verbose=False)[0]

        annotated = result.plot()  # draws boxes, keypoints, and skeleton
        people = len(result.keypoints) if result.keypoints is not None else 0
        cv2.putText(annotated, f"People: {people}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

        cv2.imshow("Pose estimation", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()