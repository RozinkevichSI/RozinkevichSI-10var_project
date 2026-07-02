from pathlib import Path
import json
import sys

def yolo_txt_to_json(txt_path, img_width, img_height):
    """Преобразует один YOLO-файл в список [x1, y1, x2, y2] (пиксели)"""
    boxes = []
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, xc, yc, w, h = map(float, parts)
            x1 = (xc - w/2) * img_width
            y1 = (yc - h/2) * img_height
            x2 = (xc + w/2) * img_width
            y2 = (yc + h/2) * img_height
            boxes.append([x1, y1, x2, y2])
    return boxes

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("Использование: python yolo_to_json.py <путь_к_txt_файлу>")
        sys.exit(1)
    txt_file = Path(sys.argv[1])
    # Размеры изображения (ширина, высота) для тестовых картинок = 3024x3024 (у SKU‑110K)
    # Если вы используете свои фото, укажите их реальные размеры
    W, H = 3024, 3024
    boxes = yolo_txt_to_json(txt_file, W, H)
    json_file = txt_file.stem + '.json'
    with open(json_file, 'w') as f:
        json.dump(boxes, f, indent=2)
    print(f"Создан {json_file} с {len(boxes)} объектами")