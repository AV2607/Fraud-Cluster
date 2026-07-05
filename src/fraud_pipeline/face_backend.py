from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FaceCandidate:
    bbox: np.ndarray
    score: float
    embedding: np.ndarray


class RetinaFaceDetector:
    """RetinaFace-style detector and ArcFace embedder.

    InsightFace is used as the default implementation because it provides the
    face detection, alignment, and 512-D ArcFace embedding stages in one model
    stack. The rest of the project only depends on this small interface.
    """

    def __init__(
        self,
        provider: str = "CPUExecutionProvider",
        det_size: tuple[int, int] = (640, 640),
    ) -> None:
        from insightface.app import FaceAnalysis

        self._app = FaceAnalysis(name="buffalo_l", providers=[provider])
        self._app.prepare(ctx_id=0 if "CUDA" in provider.upper() else -1, det_size=det_size)

    def detect_align_embed(self, image_bgr: np.ndarray) -> list[FaceCandidate]:
        faces = self._app.get(image_bgr)
        candidates: list[FaceCandidate] = []
        for face in faces:
            embedding = np.asarray(face.normed_embedding, dtype=np.float32)
            candidates.append(
                FaceCandidate(
                    bbox=np.asarray(face.bbox, dtype=np.float32),
                    score=float(face.det_score),
                    embedding=embedding,
                )
            )
        return sorted(candidates, key=lambda item: item.score, reverse=True)
