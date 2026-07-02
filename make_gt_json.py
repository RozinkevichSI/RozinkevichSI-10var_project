import cv2
from pathlib import Path
import json

IMG_NAME = 'test_6.jpg'   # имя вашего изображения
IMAGES_DIR = Path('SKU110K_yolo/images/test_sub')
LABELS_DIR = Path('SKU110K_yolo/labels/test_sub')

img_path = IMAGES_DIR / IMG_NAME
lbl_path = LABELS_DIR / (IMG_NAME[:-4] + '.txt')

img = cv2.imread(str(img_path))
H, W = img.shape[:2]

boxes = []
with open(lbl_path) as f:
    for line in f:
        cls, xc, yc, w, h = map(float, line.strip().split())
        x1 = int((xc - w/2) * W)
        y1 = int((yc - h/2) * H)
        x2 = int((xc + w/2) * W)
        y2 = int((yc + h/2) * H)
        boxes.append([x1, y1, x2, y2])

gt_file = IMG_NAME[:-4] + '_gt.json'
with open(gt_file, 'w') as f:
    json.dump(boxes, f)

print(f"Создан {gt_file} с {len(boxes)} объектами")