# infer.py
import torch
from pathlib import Path
from ultralytics import YOLO
import cv2
import numpy as np


class ReceiptDetector:
    """Класс для детекции зон на чеке с помощью YOLO модели"""

    def __init__(self, model_path="weights/best.pt", conf_threshold=0.25, imgsz=960):
        """
        Инициализация детектора

        Args:
            model_path (str): путь к модели YOLO
            conf_threshold (float): порог уверенности для детекции
            imgsz (int): размер изображения для инференса
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.model = None
        self._load_model()

        # Цвета для разных классов зон чека
        self.COLORS = {
            0: (0, 255, 0),    # items - зеленый
            1: (255, 0, 0),    # total - красный
        }

        # Названия классов (только items и total)
        self.NAMES = {0: "items", 1: "total"}

    def _load_model(self):
        """Загрузка модели YOLO"""
        try:
            if not Path(self.model_path).exists():
                raise FileNotFoundError(f"Модель не найдена: {self.model_path}")

            self.model = YOLO(self.model_path)
            print(f"[OK] Модель загружена из {self.model_path}")
        except Exception as e:
            print(f"[ERROR] Не удалось загрузить модель: {e}")
            self.model = None

    def detect_zones(self, image):
        """
        Детекция зон на изображении чека

        Args:
            image (np.ndarray): изображение чека в формате BGR

        Returns:
            list: список детектированных зон в формате
                  [{"cls": int, "conf": float, "xyxy": [x1,y1,x2,y2], "name": str}, ...]
        """
        if self.model is None:
            print("[ERROR] Модель не загружена")
            return []

        try:
            # Конвертация в RGB для YOLO
            if len(image.shape) == 3:
                img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                img_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

            results = self.model.predict(
                source=img_rgb,
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                verbose=False
            )[0]

            boxes = []
            if results.boxes is not None:
                for b in results.boxes:
                    cls = int(b.cls)
                    conf = float(b.conf)
                    xyxy = b.xyxy.cpu().tolist()[0]

                    # Фильтруем только известные классы (items и total)
                    if cls in self.NAMES:
                        boxes.append({
                            "cls": cls,
                            "conf": conf,
                            "xyxy": xyxy,
                            "name": self.NAMES[cls]
                        })

            return boxes

        except Exception as e:
            print(f"[ERROR] Ошибка при детекции зон: {e}")
            return []

    def visualize_zones(self, image, zones, show_labels=True, thickness=2):
        """
        Визуализация детектированных зон на изображении

        Args:
            image (np.ndarray): исходное изображение
            zones (list): список зон от detect_zones
            show_labels (bool): показывать ли метки с классом и уверенностью
            thickness (int): толщина рамок

        Returns:
            np.ndarray: изображение с нарисованными рамками
        """
        vis_image = image.copy()

        for zone in zones:
            x1, y1, x2, y2 = map(int, zone["xyxy"])
            cls = zone["cls"]
            conf = zone["conf"]
            name = zone["name"]

            color = self.COLORS.get(cls, (200, 200, 200))

            # Рисуем рамку
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, thickness)

            if show_labels:
                label = f"{name} {conf:.2f}"
                # Получаем размер текста для фона
                (text_width, text_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
                )

                # Рисуем фон для текста
                cv2.rectangle(
                    vis_image,
                    (x1, y1 - text_height - baseline),
                    (x1 + text_width, y1),
                    color, -1
                )

                # Рисуем текст
                cv2.putText(
                    vis_image, label, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
                )

        return vis_image


# Глобальный экземпляр детектора для использования в GUI
detector = ReceiptDetector()
