from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .dataset import ImageRecord


def load_bgr(record: ImageRecord) -> np.ndarray | None:
    if record.bytes_data is not None:
        data = np.frombuffer(record.bytes_data, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    image_path = Path(record.path)
    return cv2.imread(str(image_path), cv2.IMREAD_COLOR)
