from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import QualityConfig


@dataclass(frozen=True)
class QualityResult:
    passed: bool
    reason: str
    face_score: float
    face_width: int
    face_height: int
    blur_score: float
    brightness: float


def assess_image_quality(
    image_bgr: np.ndarray,
    bbox: np.ndarray,
    face_score: float,
    config: QualityConfig,
) -> QualityResult:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox[:4]]
    h, w = image_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    face = image_bgr[y1:y2, x1:x2]

    face_width = max(0, x2 - x1)
    face_height = max(0, y2 - y1)
    if face.size == 0:
        return _result(False, "empty_face_crop", face_score, face_width, face_height, 0.0, 0.0)

    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())

    if face_score < config.min_face_score:
        reason = "low_detector_score"
    elif min(face_width, face_height) < config.min_face_size:
        reason = "small_face"
    elif blur_score < config.min_blur_score:
        reason = "blurry_face"
    elif brightness < config.min_brightness:
        reason = "too_dark"
    elif brightness > config.max_brightness:
        reason = "too_bright"
    else:
        reason = "ok"

    return _result(reason == "ok", reason, face_score, face_width, face_height, blur_score, brightness)


def _result(
    passed: bool,
    reason: str,
    face_score: float,
    face_width: int,
    face_height: int,
    blur_score: float,
    brightness: float,
) -> QualityResult:
    return QualityResult(
        passed=passed,
        reason=reason,
        face_score=float(face_score),
        face_width=face_width,
        face_height=face_height,
        blur_score=blur_score,
        brightness=brightness,
    )
