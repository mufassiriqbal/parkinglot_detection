from ultralytics import YOLO

model = YOLO("yolo26s.pt")
model.train(data="data/data.yaml", epochs=50, imgsz=640, batch=8, workers=0, device=0)
