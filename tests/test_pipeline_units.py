from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

from src.fraud_pipeline.clustering import cluster_embeddings
from src.fraud_pipeline.config import ClusterConfig, QualityConfig
from src.fraud_pipeline.dataset import iter_image_records
from src.fraud_pipeline.quality import assess_image_quality


class DatasetTests(unittest.TestCase):
    def test_iter_zip_uses_top_level_folder_as_claimed_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "sample.zip"
            with zipfile.ZipFile(zip_path, "w") as archive:
                archive.writestr("person_a/0001.jpg", b"fake")
                archive.writestr("person_b/0002.png", b"fake")
                archive.writestr("notes.txt", b"ignore")

            records = list(iter_image_records(zip_path))

        self.assertEqual([r.claimed_identity for r in records], ["person_a", "person_b"])
        self.assertEqual([r.image_id for r in records], ["0001", "0002"])


class QualityTests(unittest.TestCase):
    def test_quality_rejects_small_face(self) -> None:
        image = np.full((100, 100, 3), 128, dtype=np.uint8)
        result = assess_image_quality(
            image_bgr=image,
            bbox=np.array([10, 10, 30, 30], dtype=np.float32),
            face_score=0.99,
            config=QualityConfig(min_face_size=64),
        )

        self.assertFalse(result.passed)
        self.assertEqual(result.reason, "small_face")

    def test_quality_accepts_clear_synthetic_face_crop(self) -> None:
        image = np.full((120, 120, 3), 128, dtype=np.uint8)
        cv2.rectangle(image, (20, 20), (100, 100), (230, 230, 230), -1)
        cv2.line(image, (20, 20), (100, 100), (10, 10, 10), 3)
        result = assess_image_quality(
            image_bgr=image,
            bbox=np.array([10, 10, 110, 110], dtype=np.float32),
            face_score=0.99,
            config=QualityConfig(min_face_size=64, min_blur_score=1.0),
        )

        self.assertTrue(result.passed)
        self.assertEqual(result.reason, "ok")


class ClusteringTests(unittest.TestCase):
    def test_cluster_embeddings_marks_too_few_samples_as_noise(self) -> None:
        embeddings = np.eye(3, 512, dtype=np.float32)
        result = cluster_embeddings(embeddings, ClusterConfig(min_cluster_size=4))

        self.assertEqual(result.labels.tolist(), [-1, -1, -1])
        self.assertEqual(result.probabilities.tolist(), [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
