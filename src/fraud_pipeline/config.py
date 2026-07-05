from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class QualityConfig:
    min_face_score: float = 0.60
    min_face_size: int = 64
    min_blur_score: float = 35.0
    min_brightness: float = 35.0
    max_brightness: float = 225.0


@dataclass(frozen=True)
class ClusterConfig:
    min_cluster_size: int = 4
    min_samples: int | None = None
    metric: str = "euclidean"
    cluster_selection_epsilon: float = 0.0


@dataclass(frozen=True)
class RunConfig:
    input_path: Path
    output_dir: Path
    max_images: int | None = None
    max_images_per_identity: int | None = None
    provider: str = "CPUExecutionProvider"
    det_size: tuple[int, int] = (640, 640)
    quality: QualityConfig = QualityConfig()
    clustering: ClusterConfig = ClusterConfig()
