import gradio as gr
import cv2
import numpy as np
import json
from ultralytics import YOLO
import datetime

model = YOLO('runs/detect/runs/detect/yolov8n_sku/weights/best.pt')

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0]); yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]); yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-6)

def process_image(image, conf=0.5, gt_file=None):
    results = model(image, conf=conf)[0]
    boxes = results.boxes.xyxy.cpu().numpy()
    scores = results.boxes.conf.cpu().numpy()
    count = len(boxes)
    img_draw = image.copy()
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_draw, f'{score:.2f}', (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    text = f'Обнаружено товаров: {count}'
    if gt_file is not None:
        try:
            with open(gt_file.name, 'r', encoding='utf-8') as f:
                gt_boxes = json.load(f)
        except Exception as e:
            print(f"Ошибка чтения GT: {e}")
            gt_boxes = []
        gt_matched = np.zeros(len(gt_boxes), dtype=bool)
        det_matched = np.zeros(len(boxes), dtype=bool)
        for i, gt in enumerate(gt_boxes):
            best_iou, best_j = 0, -1
            for j, dbox in enumerate(boxes):
                if det_matched[j]: continue
                iou = compute_iou(gt, dbox)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou > 0.5:
                gt_matched[i] = True
                det_matched[best_j] = True
                cv2.rectangle(img_draw, (int(gt[0]), int(gt[1])),
                              (int(gt[2]), int(gt[3])), (0, 255, 255), 2)
            else:
                cv2.rectangle(img_draw, (int(gt[0]), int(gt[1])),
                              (int(gt[2]), int(gt[3])), (0, 0, 255), 2)
        for j, matched in enumerate(det_matched):
            if not matched:
                x1, y1, x2, y2 = map(int, boxes[j])
                cv2.rectangle(img_draw, (x1, y1), (x2, y2), (255, 0, 0), 2)
        missed = sum(~gt_matched)
        false_pos = sum(~det_matched)
        text += f'  |  Истинных: {len(gt_boxes)}, Пропуски: {missed}, Ложные: {false_pos}'
    cv2.putText(img_draw, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    record = {
        'timestamp': datetime.datetime.now().isoformat(),
        'count': count,
        'gt_count': len(gt_boxes) if gt_file else None,
        'text': text
    }
    with open('history.json', 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
    return img_draw, text

if __name__ == '__main__':
    iface = gr.Interface(
        fn=process_image,
        inputs=[gr.Image(label="Изображение полки"),
                gr.Slider(0.1, 0.9, 0.5, label="Порог уверенности"),
                gr.File(label="Ground Truth (JSON, опционально)")],
        outputs=[gr.Image(label="Результат"), gr.Text(label="Статистика")],
        title="Подсчёт товаров на полке (SKU-110K)",
        description="Лучшая модель: YOLOv8n. Загрузите фото полки. Можно добавить эталонную разметку."
    )
    iface.launch()