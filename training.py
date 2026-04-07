from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8s.pt")
    model.train(
        data="data.yaml",
        epochs=120,
        imgsz=640,
        batch=16,
        patience=25,
        name="pothole_detector"
    )