from ultralytics import YOLO

model = YOLO(r"weights/yolov8s.pt")   # 用于迁移训练的权重文件路径

results = model.train(data="datasets/train.yaml", imgsz=640, epochs=100, batch=8, device='cpu', workers=2)