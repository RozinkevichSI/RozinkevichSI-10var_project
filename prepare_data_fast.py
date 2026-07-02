import pandas as pd
import cv2
import os, shutil
from pathlib import Path
from tqdm import tqdm
import random

def process_image_rows(img_name, group, image_dir, labels_out_dir):
    img_path = os.path.join(image_dir, img_name)
    if not os.path.exists(img_path):
        return False
    img = cv2.imread(img_path)
    if img is None:
        return False
    h, w = img.shape[:2]
    txt_path = os.path.join(labels_out_dir, Path(img_name).stem + '.txt')
    with open(txt_path, 'w') as f:
        for _, row in group.iterrows():
            x1, y1, x2, y2 = row['x1'], row['y1'], row['x2'], row['y2']
            if x2 <= x1 or y2 <= y1:
                continue
            x_center = ((x1 + x2) / 2) / w
            y_center = ((y1 + y2) / 2) / h
            width = (x2 - x1) / w
            height = (y2 - y1) / h
            f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    return True

def csv_to_yolo_with_progress(csv_path, image_dir, labels_out_dir):
    df = pd.read_csv(csv_path, header=None,
                     names=['img_name', 'x1', 'y1', 'x2', 'y2', 'class', 'w_img', 'h_img'])
    os.makedirs(labels_out_dir, exist_ok=True)
    for f in Path(labels_out_dir).glob('*.txt'):
        f.unlink()
    grouped = df.groupby('img_name')
    unique_images = list(grouped.groups.keys())
    for img_name in tqdm(unique_images, desc=f"Конвертация {Path(csv_path).stem}"):
        group = grouped.get_group(img_name)
        process_image_rows(img_name, group, image_dir, labels_out_dir)
    return unique_images

def copy_images_with_progress(images, src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    for img in tqdm(images, desc=f"Копирование в {Path(dst_dir).name}"):
        src = os.path.join(src_dir, img)
        dst = os.path.join(dst_dir, img)
        if os.path.exists(src):
            shutil.copy(src, dst)

def create_subset(src_img, src_lbl, dst_img, dst_lbl, count):
    imgs = [f for f in os.listdir(src_img) if f.endswith('.jpg')]
    chosen = random.sample(imgs, min(count, len(imgs)))
    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)
    for f in tqdm(chosen, desc=f"Подвыборка {Path(dst_img).name}"):
        shutil.copy(os.path.join(src_img, f), dst_img)
        lbl = Path(f).stem + '.txt'
        if os.path.exists(os.path.join(src_lbl, lbl)):
            shutil.copy(os.path.join(src_lbl, lbl), dst_lbl)

if __name__ == "__main__":
    base = Path('SKU110K_yolo')
    for split in ['train', 'val', 'test']:
        print(f"\n=== Обработка {split} ===")
        csv_path = f'SKU110K_fixed/annotations/annotations_{split}.csv'
        labels_dir = base / 'labels' / split
        images_dir = 'SKU110K_fixed/images/'
        unique_imgs = csv_to_yolo_with_progress(csv_path, images_dir, str(labels_dir))
        copy_images_with_progress(unique_imgs, images_dir, base / 'images' / split)
        print(f"{split}: готово ({len(unique_imgs)} изображений)")

    print("\n=== Создание подвыборок ===")
    create_subset(base/'images'/'train', base/'labels'/'train',
                  base/'images'/'train_sub', base/'labels'/'train_sub', 100)
    create_subset(base/'images'/'val', base/'labels'/'val',
                  base/'images'/'val_sub', base/'labels'/'val_sub', 100)
    create_subset(base/'images'/'test', base/'labels'/'test',
                  base/'images'/'test_sub', base/'labels'/'test_sub', 100)
    print("Подвыборки созданы: 100 train / 100 val / 100 test")