from ultralytics import YOLO


def main() -> None:
    model = YOLO("models/parking_lot_best.pt")
    metrics = model.val(data="data/data.yaml", workers=0)

    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)
    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)


if __name__ == "__main__":
    main()