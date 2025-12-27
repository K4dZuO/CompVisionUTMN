# ocr_module.py
import easyocr
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional


class ReceiptOCR:
    """Класс для распознавания текста на чеках с помощью EasyOCR"""

    def __init__(self, lang_list: List[str] = ['ru', 'en']):
        """
        Инициализация OCR

        Args:
            lang_list: список языков для распознавания
        """
        self.reader = None
        self.lang_list = lang_list
        self._init_reader()

    def _init_reader(self):
        """Инициализация EasyOCR reader"""
        try:
            self.reader = easyocr.Reader(self.lang_list, gpu=False)
            print(f"[OK] OCR инициализирован для языков: {self.lang_list}")
        except Exception as e:
            print(f"[ERROR] Не удалось инициализировать OCR: {e}")
            self.reader = None

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Предварительная обработка изображения для улучшения OCR

        Args:
            image: изображение зоны чека

        Returns:
            обработанное изображение
        """
        # Конвертация в grayscale если нужно
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Увеличение контраста
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # Шумоподавление
        denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)

        # Морфологическая обработка для улучшения текста
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        morphed = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)

        return morphed

    def extract_text_from_zone(self, image: np.ndarray, zone_bbox: Tuple[int, int, int, int]) -> str:
        """
        Распознавание текста в указанной зоне изображения

        Args:
            image: полное изображение чека
            zone_bbox: координаты зоны (x1, y1, x2, y2)

        Returns:
            распознанный текст
        """
        if self.reader is None:
            return "OCR не инициализирован"

        try:
            x1, y1, x2, y2 = zone_bbox

            # Вырезаем зону из изображения
            zone_img = image[y1:y2, x1:x2]

            if zone_img.size == 0:
                return "Пустая зона"

            # Предварительная обработка
            processed = self.preprocess_image(zone_img)

            # Распознавание текста
            results = self.reader.readtext(processed, detail=0, paragraph=True)

            if results:
                # Объединяем все распознанные строки в один текст
                text = ' '.join(results)
                # Очистка текста от лишних пробелов
                text = ' '.join(text.split())
                return text if text else "Текст не распознан"
            else:
                return "Текст не найден"

        except Exception as e:
            print(f"[ERROR] Ошибка OCR: {e}")
            return f"Ошибка распознавания: {str(e)}"

    def process_zones_text(self, image: np.ndarray, zones: List[Dict]) -> Dict[str, str]:
        """
        Обработка всех зон чека и извлечение текста

        Args:
            image: изображение чека
            zones: список зон от детектора

        Returns:
            словарь с текстом по зонам {"items": text, "total": text}
        """
        results = {}

        for zone in zones:
            zone_name = zone["name"]
            zone_bbox = tuple(map(int, zone["xyxy"]))

            text = self.extract_text_from_zone(image, zone_bbox)
            results[zone_name] = text

        return results


# Глобальный экземпляр OCR
ocr_processor = ReceiptOCR()
