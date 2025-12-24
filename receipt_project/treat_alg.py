import cv2
import numpy as np

def detect_receipt_bbox(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=5)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=5)

    grad = cv2.magnitude(sobel_x, sobel_y)
    grad = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    _, binary = cv2.threshold(
        grad, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    print("Бинаризовали")

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    h, w = gray.shape
    img_area = h * w
    MIN_AREA_RATIO = 0.05

    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) >= MIN_AREA_RATIO * img_area:
            x, y, cw, ch = cv2.boundingRect(cnt)
            boxes.append((x, y, x + cw, y + ch))
    print("Нашли контуры")

    if not boxes:
        return None

    x_min = min(b[0] for b in boxes)
    y_min = min(b[1] for b in boxes)
    x_max = max(b[2] for b in boxes)
    y_max = max(b[3] for b in boxes)

    return x_min, y_min, x_max, y_max
