from ultralytics import YOLO

model = YOLO("runs/detect/train2/weights/best.pt")  # 用于detect的权重文件路径

results = model.predict(source="ultralytics/assets/20230406_190410.png", imgsz=640, show=True, save=True)