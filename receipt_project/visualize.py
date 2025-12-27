# visualize.py
import cv2
import torch
from pathlib import Path

PRED_PATH = "predictions/raw_preds.pt"
IMG_DIR = "test_receipts"
OUT_DIR = "viz"

Path(OUT_DIR).mkdir(exist_ok=True)

preds = torch.load(PRED_PATH)

COLORS = {
    0: (0, 255, 0),    # items
    1: (255, 0, 0),    # total
    2: (0, 0, 255),    # datetime
}

NAMES = {0: "items", 1: "total", 2: "datetime"}

for name, boxes in preds.items():
    img = cv2.imread(str(Path(IMG_DIR) / name))

    if img is None:
        continue

    for b in boxes:
        x1, y1, x2, y2 = map(int, b["xyxy"])
        cls = b["cls"]
        conf = b["conf"]

        color = COLORS.get(cls, (200, 200, 200))
        label = f"{NAMES[cls]} {conf:.2f}"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img, label, (x1, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )

    cv2.imwrite(str(Path(OUT_DIR) / name), img)

print("[OK] визуализация готова")
