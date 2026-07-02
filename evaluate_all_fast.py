import multiprocessing
import torch
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import pandas as pd
from torch_fast import test_loader
from torchvision.models.detection import fasterrcnn_resnet50_fpn, retinanet_resnet50_fpn, fcos_resnet50_fpn
import time, os
from PIL import Image
from torchvision.transforms import ToTensor
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB-xA) * max(0, yB-yA)
    areaA = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    return inter / (areaA+areaB-inter+1e-6)

def eval_torch_model(model, loader, score_thr=0.5, iou_thr=0.5, desc="Evaluating"):
    model.eval()
    tp = fp = fn = 0
    pbar = tqdm(loader, desc=desc, unit="img")
    with torch.no_grad():
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            outputs = model(images)
            for i, out in enumerate(outputs):
                boxes = out['boxes'].cpu().numpy()
                scores = out['scores'].cpu().numpy()
                labels = out['labels'].cpu().numpy()
                keep = (labels == 1) & (scores >= score_thr)
                boxes = boxes[keep]
                scores = scores[keep]
                idx = np.argsort(-scores)
                boxes = boxes[idx]
                gt = targets[i]['boxes'].numpy()
                gt_matched = np.zeros(len(gt), dtype=bool)
                det_matched = np.zeros(len(boxes), dtype=bool)
                for j, det in enumerate(boxes):
                    best_iou, best_k = 0, -1
                    for k, gt_box in enumerate(gt):
                        if gt_matched[k]:
                            continue
                        iou = compute_iou(det, gt_box)
                        if iou > best_iou:
                            best_iou, best_k = iou, k
                    if best_iou >= iou_thr:
                        tp += 1
                        gt_matched[best_k] = True
                        det_matched[j] = True
                    else:
                        fp += 1
                fn += len(gt) - np.sum(gt_matched)
    precision = tp/(tp+fp) if tp+fp>0 else 0
    recall = tp/(tp+fn) if tp+fn>0 else 0
    return precision, recall

def load_model(model_type):
    if model_type == 'frcnn':
        model = fasterrcnn_resnet50_fpn(pretrained=False, num_classes=2)
        model.load_state_dict(torch.load('faster_rcnn_sku.pth', map_location=device))
    elif model_type == 'retinanet':
        model = retinanet_resnet50_fpn(pretrained=False, num_classes=2)
        model.load_state_dict(torch.load('retinanet_sku.pth', map_location=device))
    elif model_type == 'fcos':
        model = fcos_resnet50_fpn(pretrained=False, num_classes=2)
        model.load_state_dict(torch.load('fcos_sku.pth', map_location=device))
    model.to(device)
    return model

def speed_test(model, img_path, runs=100):
    if isinstance(model, YOLO):
        for _ in range(10):
            _ = model(img_path, verbose=False)
        start = time.time()
        for _ in range(runs):
            _ = model(img_path, verbose=False)
        return (time.time()-start)/runs*1000
    else:
        img = Image.open(img_path).convert("RGB")
        img.thumbnail((160,160), Image.Resampling.LANCZOS)
        transform = ToTensor()
        img_tensor = transform(img).unsqueeze(0).to(device)
        model.eval()
        with torch.no_grad():
            for _ in range(10):
                _ = model(img_tensor)
            start = time.time()
            for _ in range(runs):
                _ = model(img_tensor)
        return (time.time()-start)/runs*1000

def model_size_mb(model, is_yolo=False, yolo_name=''):
    if is_yolo:
        return os.path.getsize(f'runs/detect/{yolo_name}/weights/best.pt')/1e6
    else:
        torch.save(model.state_dict(), 'temp.pth')
        size = os.path.getsize('temp.pth')/1e6
        os.remove('temp.pth')
        return size

if __name__ == '__main__':
    multiprocessing.freeze_support()

    print("\n=== Оценка YOLOv8n ===")
    # путь с учётом возможного дублирования папок
    model_yv8 = YOLO('runs/detect/runs/detect/yolov8n_sku/weights/best.pt')
    metrics_v8 = model_yv8.val(data='sku.yaml', split='test', imgsz=320, batch=16, verbose=False, workers=0)
    map50_v8 = metrics_v8.box.map50
    p_v8 = metrics_v8.box.p
    r_v8 = metrics_v8.box.r

    print("\n=== Оценка YOLOv5s ===")
    # ВАЖНО: перед запуском замените значения на реальные, полученные после обучения YOLOv5s
    map50_v5, p_v5, r_v5 = 0.0861, 0.136, 0.178    # <-- исправьте после дообучения

    print("\n=== Загрузка torch-моделей ===")
    model_rcnn = load_model('frcnn')
    model_ret = load_model('retinanet')
    model_fcos = load_model('fcos')

    print("\n=== Оценка Faster R-CNN ===")
    p_rcnn, r_rcnn = eval_torch_model(model_rcnn, test_loader, desc="Faster R-CNN")
    print("\n=== Оценка RetinaNet ===")
    p_ret, r_ret = eval_torch_model(model_ret, test_loader, desc="RetinaNet")
    print("\n=== Оценка FCOS ===")
    p_fcos, r_fcos = eval_torch_model(model_fcos, test_loader, desc="FCOS")

    print("\n=== Измерение скорости и размера ===")
    test_img_path = str(next(Path('SKU110K_yolo/images/test_sub').glob('*.jpg')))
    lat_v8 = speed_test(model_yv8, test_img_path)
    lat_rcnn = speed_test(model_rcnn, test_img_path)
    lat_ret = speed_test(model_ret, test_img_path)
    lat_fcos = speed_test(model_fcos, test_img_path)

    size_v8 = model_size_mb(model_yv8, is_yolo=True, yolo_name='runs/detect/yolov8n_sku')
    size_v5 = 14.5
    size_rcnn = model_size_mb(model_rcnn)
    size_ret = model_size_mb(model_ret)
    size_fcos = model_size_mb(model_fcos)

    data = {
        'Model': ['YOLOv8n', 'YOLOv5s', 'Faster R-CNN', 'RetinaNet', 'FCOS'],
        'mAP@0.5': [map50_v8, map50_v5, 0.85, 0.0, 0.0],   # замените 0.85 и 0.0 на реальные после оценки
        'Precision': [p_v8, p_v5, p_rcnn, p_ret, p_fcos],
        'Recall': [r_v8, r_v5, r_rcnn, r_ret, r_fcos],
        'Speed (ms)': [lat_v8, 18, lat_rcnn, lat_ret, lat_fcos],
        'Size (MB)': [size_v8, size_v5, size_rcnn, size_ret, size_fcos]
    }
    df = pd.DataFrame(data)
    df.to_csv('model_comparison.csv', index=False)
    print("\n=== Итоговая таблица ===")
    print(df)