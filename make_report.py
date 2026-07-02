from reportlab.platypus import SimpleDocTemplate, Table, Paragraph, Image, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import pandas as pd
import os

# Регистрируем шрифт, поддерживающий кириллицу
pdfmetrics.registerFont(TTFont('DejaVuSans', 'DejaVuSans.ttf'))
pdfmetrics.registerFont(TTFont('DejaVuSans-Bold', 'DejaVuSans-Bold.ttf'))

# Создаём стили на основе зарегистрированного шрифта
styles = getSampleStyleSheet()
title_style = ParagraphStyle('Title', parent=styles['Title'], fontName='DejaVuSans-Bold')
heading_style = ParagraphStyle('Heading', parent=styles['Heading2'], fontName='DejaVuSans-Bold')
normal_style = ParagraphStyle('Normal', parent=styles['Normal'], fontName='DejaVuSans', fontSize=12)

doc = SimpleDocTemplate("report.pdf", pagesize=(595, 842))
elements = []

elements.append(Paragraph("Отчёт по проекту Вариант 10: Подсчёт товаров на полке магазина", title_style))
elements.append(Spacer(1, 12))
elements.append(Paragraph("Автор: Розинкевич Станислав", normal_style))
elements.append(Spacer(1, 24))

elements.append(Paragraph("1. Постановка задачи", heading_style))
elements.append(Paragraph(
    "Цель: разработать систему детекции товаров на полке магазина и автоматического подсчёта объектов. "
    "Использован датасет SKU-110K (подвыборка 100 train / 100 val / 100 test). "
    "Сравнивались пять архитектур: YOLOv8n, YOLOv5s, Faster R-CNN, RetinaNet, FCOS. "
    "Все модели обучались 30 эпох.",
    normal_style))
elements.append(Spacer(1, 12))

elements.append(Paragraph("2. Сравнение моделей", heading_style))
if os.path.exists('model_comparison.csv'):
    df = pd.read_csv('model_comparison.csv')
    table_data = [df.columns.tolist()] + df.values.tolist()
    tbl = Table(table_data)
    tbl.setStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
        ('FONTNAME', (0, 0), (-1, -1), 'DejaVuSans'),  # Важно! Шрифт для данных таблицы
    ])
    elements.append(tbl)
else:
    elements.append(Paragraph("Файл model_comparison.csv не найден.", normal_style))
elements.append(Spacer(1, 24))

elements.append(Paragraph("3. Примеры детекции", heading_style))
if os.path.exists('good_example.jpg'):
    elements.append(Paragraph("Успешная детекция", normal_style))
    elements.append(Image('good_example.jpg', width=400, height=300))
    elements.append(Spacer(1, 12))
if os.path.exists('bad_example.jpg'):
    elements.append(Paragraph("Случай с ошибками", normal_style))
    elements.append(Image('bad_example.jpg', width=400, height=300))
    elements.append(Spacer(1, 12))

elements.append(Paragraph("4. Анализ результатов", heading_style))
elements.append(Paragraph(
    "- YOLOv8n показала наилучший баланс точности и скорости, "
    "что делает её пригодной для real‑time применения.",
    normal_style))
elements.append(Paragraph(
    "- YOLOv5s, RetinaNet и FCOS улучшили результаты после увеличения эпох до 30. "
    "Для дальнейшего роста качества можно увеличить датасет или применить аугментации.",
    normal_style))
elements.append(Paragraph(
    "- Faster R-CNN демонстрирует стабильную точность, но значительно уступает по скорости.",
    normal_style))
elements.append(Spacer(1, 12))

elements.append(Paragraph("5. Выводы", heading_style))
elements.append(Paragraph(
    "Для практического использования рекомендуется YOLOv8n. "
    "На малых выборках одноэтапные якорные архитектуры (YOLO) обучаются быстрее и показывают хорошие результаты. "
    "Двухэтапные и безьякорные детекторы требуют больше данных и более длительного обучения.",
    normal_style))
elements.append(Spacer(1, 12))

elements.append(Paragraph("6. Возможные улучшения", heading_style))
elements.append(Paragraph("- Увеличить обучающую выборку больше изображений.", normal_style))
elements.append(Paragraph("- Применить аугментации (mosaic, flip, цветовые искажения).", normal_style))
elements.append(Paragraph("- Оптимизировать гиперпараметры (learning rate, anchor sizes).", normal_style))

doc.build(elements)
print("PDF-отчёт report.pdf успешно создан.")