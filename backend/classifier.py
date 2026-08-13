"""
Waste image classifier.

Loads a trained TensorFlow model (produced by model/train_model.py) if
one is present at MODEL_PATH. Otherwise falls back to a simple OpenCV
heuristic (color-histogram + edge-density based) classifier so the
rest of the system (API, dashboard, route optimizer) is runnable and
demoable before a labeled dataset is available.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "model" / "artifacts"
MODEL_PATH = MODEL_DIR / "waste_classifier.keras"
LABELS = ["plastic", "organic", "recyclable", "hazardous"]
IMG_SIZE = (224, 224)


class WasteClassifier:
    def __init__(self):
        self.model = None
        self.model_used = "heuristic"
        self._try_load_model()

    def _try_load_model(self) -> None:
        if MODEL_PATH.exists():
            try:
                import tensorflow as tf  # imported lazily: heavy dependency

                self.model = tf.keras.models.load_model(MODEL_PATH)
                self.model_used = "cnn"
            except Exception as exc:  # pragma: no cover
                print(f"[classifier] Could not load trained model, "
                      f"falling back to heuristic: {exc}")
                self.model = None
                self.model_used = "heuristic"

    # ---------------------------------------------------------------
    # Pre-processing (OpenCV)
    # ---------------------------------------------------------------
    @staticmethod
    def preprocess(image_bytes: bytes) -> np.ndarray:
        """Decode raw image bytes -> denoised, resized, normalized array."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image")

        img = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
        img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img_rgb

    # ---------------------------------------------------------------
    # Inference
    # ---------------------------------------------------------------
    def predict(self, image_bytes: bytes) -> Tuple[str, float]:
        img_rgb = self.preprocess(image_bytes)

        if self.model is not None:
            return self._predict_cnn(img_rgb)
        return self._predict_heuristic(img_rgb)

    def _predict_cnn(self, img_rgb: np.ndarray) -> Tuple[str, float]:
        batch = np.expand_dims(img_rgb.astype("float32") / 255.0, axis=0)
        probs = self.model.predict(batch, verbose=0)[0]
        idx = int(np.argmax(probs))
        return LABELS[idx], float(probs[idx])

    def _predict_heuristic(self, img_rgb: np.ndarray) -> Tuple[str, float]:
        """
        Lightweight stand-in classifier used until a trained CNN is
        available. Uses color distribution + edge density as weak
        signals:
          - High green/brown hue share, low edge density -> organic
          - High reflective/blue-ish or clear plastic sheen, mid edge
            density -> plastic
          - Metallic gray / high edge density (cans, glass, paper
            edges) -> recyclable
          - Bright warning colors (red/orange/yellow clusters, common
            on hazard labels) -> hazardous
        This is NOT a substitute for the trained CNN — swap it out by
        training model/train_model.py and dropping the resulting
        .keras file into model/artifacts/.
        """
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)

        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edge_density = float(np.mean(edges > 0))

        # Hue masks (OpenCV H range 0-179)
        green_brown_mask = ((h >= 20) & (h <= 45)) | ((h >= 45) & (h <= 85))
        # Stricter warning-color mask: high saturation is required so
        # muted browns/tans (cardboard, dry organic matter) don't get
        # mistaken for hazard-label orange/red.
        warning_mask = ((h <= 10) | (h >= 172)) & (s > 150) & (v > 120)
        warning_mask |= (h >= 12) & (h <= 30) & (s > 190) & (v > 180)  # saturated orange/yellow

        green_brown_ratio = float(np.mean(green_brown_mask))
        warning_ratio = float(np.mean(warning_mask))
        mean_saturation = float(np.mean(s)) / 255.0

        mean_value = float(np.mean(v)) / 255.0

        # Rule-based decision path: each class needs its OWN distinct
        # evidence to win, rather than all four competing on the same
        # one or two continuous signals (which is what let a single
        # axis like edge_density silently dominate every prediction).
        scores = {
            "hazardous": 0.0,
            "organic": 0.0,
            "recyclable": 0.0,
            "plastic": 0.0,
        }

        # Hazardous: needs a real concentration of warning colors,
        # not just a few stray red/orange pixels.
        if warning_ratio > 0.18:
            scores["hazardous"] = 1.3 + warning_ratio

        # Organic: dominant green/brown hue AND fairly smooth (food,
        # peels, plant matter don't have dense sharp edges).
        if green_brown_ratio > 0.30:
            scores["organic"] = 1.2 + green_brown_ratio * (1.3 - edge_density)

        # Recyclable: busy/textured AND desaturated (paper, cardboard,
        # crumpled/torn material, metal) — texture alone isn't enough,
        # it also has to look dull, not colorful.
        if edge_density > 0.10 and mean_saturation < 0.40:
            scores["recyclable"] = 1.0 + edge_density * (1.0 - mean_saturation)

        # Plastic: smoother AND reasonably saturated/bright (glossy
        # colored bottles, bags, containers).
        if mean_saturation > 0.28 and edge_density < 0.22:
            scores["plastic"] = 1.0 + mean_saturation * (1.0 - edge_density) + mean_value * 0.2

        # If nothing cleared its threshold, fall back to whichever
        # raw signal is comparatively strongest.
        if max(scores.values()) == 0.0:
            fallback = {
                "hazardous": warning_ratio * 2.0,
                "organic": green_brown_ratio * 1.5,
                "recyclable": edge_density * 1.2,
                "plastic": mean_saturation,
            }
            label = max(fallback, key=fallback.get)
            confidence = 0.45
            return label, confidence

        label = max(scores, key=scores.get)
        total = sum(scores.values()) + 1e-6
        confidence = min(0.93, max(0.42, scores[label] / total))
        return label, confidence


# Singleton instance used by the FastAPI app
classifier = WasteClassifier()
