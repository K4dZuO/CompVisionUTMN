import sys
import cv2
import numpy as np
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QPushButton, QLabel, QFileDialog,
    QTextEdit, QHBoxLayout, QVBoxLayout,
    QGraphicsView, QGraphicsScene, QGridLayout, QMessageBox
)
from PySide6.QtGui import QPixmap, QImage, QWheelEvent
from PySide6.QtCore import Qt

from treat_alg import detect_receipt_bbox
from layout_model import LayoutModel
from infer import detector
from ocr_module import ocr_processor

def cv_to_qpixmap(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = img_rgb.shape
    bytes_per_line = ch * w
    qimg = QImage(
        img_rgb.data, w, h,
        bytes_per_line, QImage.Format_RGB888
    )
    return QPixmap.fromImage(qimg)


# ======================================================
# Виджет изображения с zoom
# ======================================================
class ImageView(QGraphicsView):
    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.pixmap_item = None

        self.setRenderHints(self.renderHints())
        self.setDragMode(QGraphicsView.ScrollHandDrag)

    def set_image(self, pixmap: QPixmap):
        self.scene.clear()
        self.pixmap_item = self.scene.addPixmap(pixmap)
        self.setSceneRect(self.pixmap_item.boundingRect())
        self.resetTransform()

    def wheelEvent(self, event: QWheelEvent):
        if event.angleDelta().y() > 0:
            self.scale(1.2, 1.2)
        else:
            self.scale(0.85, 0.85)

def make_image_with_zoom(view, btn_plus, btn_minus):
    container = QWidget()
    grid = QGridLayout(container)
    grid.setContentsMargins(0, 0, 0, 0)

    grid.addWidget(view, 0, 0)

    zoom_layout = QVBoxLayout()
    zoom_layout.addWidget(btn_plus)
    zoom_layout.addWidget(btn_minus)
    zoom_layout.addStretch()

    grid.addLayout(zoom_layout, 0, 0, alignment=Qt.AlignRight | Qt.AlignTop)

    return container

# ======================================================
# Главное окно
# ======================================================
class ReceiptApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Receipt Recognition MVP")
        self.resize(1400, 850)

        self.image = None
        self.image_path = None
        self.detected_zones = []  # Детектированные зоны чека

        # ---- Кнопки загрузки ----
        self.btn_load = QPushButton("Загрузить")
        self.btn_process = QPushButton("Обработать")

        self.label_filename = QLabel("Файл: не выбран")
        self.label_filename.setStyleSheet("color: gray;")

        # ---- Изображения ----
        self.view_left = ImageView()
        self.view_right = ImageView()

        # более вытянутые рамки
        self.view_left.setFixedSize(480, 650)
        self.view_right.setFixedSize(480, 650)

        # ---- Zoom-кнопки ----
        self.btn_left_zoom_in = QPushButton("＋")
        self.btn_left_zoom_out = QPushButton("－")
        self.btn_right_zoom_in = QPushButton("＋")
        self.btn_right_zoom_out = QPushButton("－")

        # ---- OCR ----
        self.text_items = QTextEdit()
        self.text_total = QTextEdit()

        self.text_items.setPlaceholderText("Блок товаров (OCR)")
        self.text_total.setPlaceholderText("Блок итогов (OCR)")

        # ---- Layouts ----
        top_layout = QHBoxLayout()
        top_layout.addWidget(self.btn_load)
        top_layout.addWidget(self.btn_process)
        top_layout.addWidget(self.label_filename)
        top_layout.addStretch()

        left_layout = QVBoxLayout()
        left_layout.addWidget(QLabel("Исходное изображение"))

        left_zoom = QHBoxLayout()
        left_zoom.addStretch()
        left_zoom.addWidget(self.btn_left_zoom_in)
        left_zoom.addWidget(self.btn_left_zoom_out)

        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("Выделенный чек"))

        right_zoom = QHBoxLayout()
        right_zoom.addStretch()
        right_zoom.addWidget(self.btn_right_zoom_in)
        right_zoom.addWidget(self.btn_right_zoom_out)

        left_image = make_image_with_zoom(
            self.view_left,
            self.btn_left_zoom_in,
            self.btn_left_zoom_out
        )

        right_image = make_image_with_zoom(
            self.view_right,
            self.btn_right_zoom_in,
            self.btn_right_zoom_out
        )

        left_layout.addWidget(left_image)
        right_layout.addWidget(right_image)

        
        img_layout = QHBoxLayout()
        img_layout.addLayout(left_layout)
        img_layout.addLayout(right_layout)

        ocr_layout = QVBoxLayout()
        ocr_layout.addWidget(QLabel("Товары"))
        ocr_layout.addWidget(self.text_items)
        ocr_layout.addWidget(QLabel("Итог"))
        ocr_layout.addWidget(self.text_total)

        main_layout = QVBoxLayout()
        main_layout.addLayout(top_layout)
        main_layout.addLayout(img_layout)
        main_layout.addLayout(ocr_layout)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        # ---- Signals ----
        self.btn_load.clicked.connect(self.load_image)
        self.btn_process.clicked.connect(self.process_image)

        self.btn_left_zoom_in.clicked.connect(lambda: self.view_left.scale(1.2, 1.2))
        self.btn_left_zoom_out.clicked.connect(lambda: self.view_left.scale(0.85, 0.85))
        self.btn_right_zoom_in.clicked.connect(lambda: self.view_right.scale(1.2, 1.2))
        self.btn_right_zoom_out.clicked.connect(lambda: self.view_right.scale(0.85, 0.85))

    # --------------------------------------------------
    def load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать изображение",
            ".", "Images (*.png *.jpg *.jpeg)"
        )
        if not path:
            return

        self.image_path = Path(path)
        self.image = cv2.imread(path)

        pix = cv_to_qpixmap(self.image)
        self.view_left.set_image(pix)
        self.view_right.scene.clear()

        self.label_filename.setText(f"Файл: {self.image_path.name}")
        self.text_items.clear()
        self.text_total.clear()
        self.detected_zones = []  # Очистка предыдущих зон


    def process_image(self):
        if self.image is None:
            return

        # Шаг 1: Детекция области чека
        bbox = detect_receipt_bbox(self.image)
        if bbox is None:
            msg = QMessageBox(self)
            msg.setWindowTitle("Предупреждение")
            msg.setText("Не удалось выделить тело чека")
            msg.setStandardButtons(QMessageBox.StandardButton.Yes)
            msg.exec()
            return

        x1, y1, x2, y2 = bbox
        receipt = self.image[y1:y2, x1:x2]

        # Шаг 2: Детекция зон на чеке с помощью YOLO
        print("[INFO] Детекция зон чека...")
        self.detected_zones = detector.detect_zones(receipt)

        # Шаг 3: Визуализация детектированных зон
        if self.detected_zones:
            receipt_with_zones = detector.visualize_zones(receipt, self.detected_zones)
            print(f"[OK] Найдено {len(self.detected_zones)} зон")
        else:
            receipt_with_zones = receipt.copy()
            print("[WARNING] Зоны не детектированы")

        # Шаг 4: OCR распознавание текста в зонах
        print("[INFO] Распознавание текста в зонах...")
        ocr_results = ocr_processor.process_zones_text(receipt, self.detected_zones)

        # Шаг 5: Формирование текста для отображения
        items_text = self._format_items_text(ocr_results.get("items", ""))
        text_total = self._format_total_text(ocr_results.get("total", ""))

        # Шаг 6: Отображение результата
        pix = cv_to_qpixmap(receipt_with_zones)
        self.view_right.set_image(pix)

        # Обновление текстовых полей
        self.text_items.setText(items_text)
        self.text_total.setText(text_total)

    def _format_items_text(self, ocr_text=""):
        """Форматирование текста для зоны товаров"""
        zones_items = [z for z in self.detected_zones if z["name"] == "items"]

        text = "=== СПИСОК ТОВАРОВ ===\n\n"

        if not zones_items:
            text += "Зона товаров не найдена"
        else:
            zone = zones_items[0]  # Берем первую найденную зону items
            x1, y1, x2, y2 = map(int, zone["xyxy"])
            conf = zone["conf"]
            text += f"Зона обнаружена (уверенность: {conf:.2f})\n"
            text += f"Координаты: ({x1},{y1}) - ({x2},{y2})\n\n"

            if ocr_text and ocr_text not in ["Текст не найден", "Текст не распознан", "Пустая зона"]:
                text += "Распознанный текст:\n"
                text += ocr_text
            else:
                text += "Текст не распознан или отсутствует"

        return text.strip()

    def _format_total_text(self, ocr_text=""):
        """Форматирование текста для зоны итогов"""
        zones_total = [z for z in self.detected_zones if z["name"] == "total"]

        text = "=== ИТОГ ===\n\n"

        if not zones_total:
            text += "Зона итогов не найдена"
        else:
            zone = zones_total[0]  # Берем первую найденную зону total
            x1, y1, x2, y2 = map(int, zone["xyxy"])
            conf = zone["conf"]
            text += f"Зона обнаружена (уверенность: {conf:.2f})\n"
            text += f"Координаты: ({x1},{y1}) - ({x2},{y2})\n\n"

            if ocr_text and ocr_text not in ["Текст не найден", "Текст не распознан", "Пустая зона"]:
                text += "Распознанный текст:\n"
                text += ocr_text
            else:
                text += "Текст не распознан или отсутствует"

        return text.strip()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ReceiptApp()
    window.show()
    sys.exit(app.exec())
