import multiprocessing
from ultralytics import YOLO

if __name__ == '__main__':
    multiprocessing.freeze_support()
    model = YOLO('yolov8n.pt')
    model.train(
        data='sku.yaml',
        epochs=30,
        imgsz=320,
        batch=16,
        name='yolov8n_sku',
        patience=5,          # ранняя остановка, если не улучшается 5 эпох
        project='runs/detect',
        exist_ok=True,
        workers=0
    )