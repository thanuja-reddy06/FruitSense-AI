
from pathlib import Path
from functools import lru_cache
from PIL import Image
from ultralytics import YOLO
from threading import Lock
import numpy as np
import cv2
import base64
import io

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"
PREDICT_LOCK = Lock()


@lru_cache(maxsize=1)
def load_models():
    detector = YOLO(
        str(MODEL_DIR / "ripeness_detector.pt")
    )

    classifier = YOLO(
        str(MODEL_DIR / "fruit_classifier.pt")
    )

    return detector, classifier


def predict(stream):

    im = Image.open(stream).convert("RGB")

    image = cv2.cvtColor(
        np.array(im),
        cv2.COLOR_RGB2BGR
    )

    detector, classifier = load_models()

    with PREDICT_LOCK:
        result = detector.predict(
            source=image,
            conf=0.50,
            imgsz=960,
            augment=True,
            iou=0.45,
            device="cpu",
            verbose=False
        )[0]

        detections = []

        colors = {
            "unripe": (0, 165, 255),
            "ripe": (0, 200, 0),
            "overripe": (0, 0, 255)
        }

        recommendations = {
            "unripe": "Allow the fruit to ripen.",
            "ripe": "Likely ready to eat. Check freshness.",
            "overripe": "Check for spoilage before use."
        }

        h, w = image.shape[:2]

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            crop = image[y1:y2, x1:x2].copy()

            if crop.size == 0:
                continue

            original = detector.names[
                int(box.cls.item())
            ]

            ripeness = original.split("-")[-1]

            detector_conf = float(box.conf.item())

            prediction = classifier.predict(
                source=crop,
                imgsz=224,
                device="cpu",
                verbose=False
            )[0]

            fruit = prediction.names[
                prediction.probs.top1
            ]

            fruit_conf = float(
                prediction.probs.top1conf.item()
            )

            label = (
                f"{fruit.title()} - "
                f"{ripeness.title()}"
            )

            detections.append({
                "label": label,
                "fruit": fruit.title(),
                "ripeness": ripeness.title(),
                "confidence": round(
                    detector_conf * 100, 2
                ),
                "fruit_confidence": round(
                    fruit_conf * 100, 2
                ),
                "original_prediction": original,
                "uncertain": (
                    detector_conf < 0.65
                    or fruit_conf < 0.80
                    or fruit != original.split("-")[0]
                ),
                "recommendation": recommendations.get(
                    ripeness, ""
                ),
                "bbox": [x1, y1, x2, y2]
            })

        for item in detections:

            x1, y1, x2, y2 = item["bbox"]

            color = colors.get(
                item["ripeness"].lower(),
                (255, 255, 255)
            )

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                color,
                3
            )

            cv2.putText(
                image,
                item["label"],
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    buffer = io.BytesIO()

    output = Image.fromarray(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    )

    output.save(buffer, format="JPEG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode()

    return {
        "detections": detections,
        "count": len(detections),
        "image": "data:image/jpeg;base64," + encoded
    }
