from ultralytics import YOLO

model = YOLO("models/parking_lot_best.pt")
results = model("C:\\Users\\DELL\\Desktop\\parking_lot_monitoring\\data\\valid\\images\\parking_20261216_190556_jpg.rf.IQGXONovle5jQzOGSpAx.jpg", device=0)

results[0].save(filename="result.jpg")
print("Saved result2.jpg")