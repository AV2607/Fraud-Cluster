from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from .clustering import cluster_embeddings
from .config import RunConfig
from .dataset import ImageRecord, iter_image_records
from .face_backend import RetinaFaceDetector
from .image_io import load_bgr
from .quality import assess_image_quality
from .reporting import write_csv, write_json


def run_pipeline(config: RunConfig) -> dict[str, Any]:
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    detector = RetinaFaceDetector(provider=config.provider, det_size=config.det_size)
    accepted_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    embeddings: list[np.ndarray] = []
    seen_by_identity: Counter[str] = Counter()

    records = _limited_records(iter_image_records(config.input_path), config)
    for record in tqdm(records, desc="Enrollment attempts", unit="img"):
        if (
            config.max_images_per_identity is not None
            and seen_by_identity[record.claimed_identity] >= config.max_images_per_identity
        ):
            continue
        seen_by_identity[record.claimed_identity] += 1

        image_bgr = load_bgr(record)
        if image_bgr is None:
            rejected_rows.append(_reject_row(record, "unreadable_image"))
            continue

        faces = detector.detect_align_embed(image_bgr)
        if not faces:
            rejected_rows.append(_reject_row(record, "no_face_detected"))
            continue

        face = faces[0]
        quality = assess_image_quality(image_bgr, face.bbox, face.score, config.quality)
        if not quality.passed:
            row = _reject_row(record, quality.reason)
            row.update(_quality_fields(quality))
            rejected_rows.append(row)
            continue

        embeddings.append(face.embedding)
        row = {
            "claimed_identity": record.claimed_identity,
            "image_id": record.image_id,
            "path": record.path,
            "status": "accepted",
            "cluster_id": "",
            "cluster_probability": "",
            "decision": "",
        }
        row.update(_quality_fields(quality))
        accepted_rows.append(row)

    if embeddings:
        embedding_matrix = np.vstack(embeddings).astype(np.float32)
        clusters = cluster_embeddings(embedding_matrix, config.clustering)
    else:
        clusters = cluster_embeddings(np.empty((0, 512), dtype=np.float32), config.clustering)

    for row, cluster_id, probability in zip(accepted_rows, clusters.labels, clusters.probabilities):
        row["cluster_id"] = int(cluster_id)
        row["cluster_probability"] = round(float(probability), 6)

    cluster_rows, fraud_alert_rows = _compare_claimed_identities(accepted_rows)
    all_enrollments = accepted_rows + rejected_rows

    write_csv(output_dir / "enrollments.csv", all_enrollments, fieldnames=_enrollment_fieldnames())
    write_csv(output_dir / "clusters.csv", cluster_rows, fieldnames=_cluster_fieldnames())
    write_csv(output_dir / "fraud_alerts.csv", fraud_alert_rows, fieldnames=_cluster_fieldnames())

    summary = {
        "input_path": str(config.input_path),
        "output_dir": str(output_dir),
        "accepted": len(accepted_rows),
        "rejected": len(rejected_rows),
        "clusters": len(cluster_rows),
        "fraud_alert_clusters": len(fraud_alert_rows),
        "quality": config.quality.__dict__,
        "clustering": config.clustering.__dict__,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def _limited_records(records: Any, config: RunConfig) -> Any:
    for idx, record in enumerate(records):
        if config.max_images is not None and idx >= config.max_images:
            break
        yield record


def _compare_claimed_identities(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cluster_id = int(row["cluster_id"])
        if cluster_id >= 0:
            grouped[cluster_id].append(row)

    cluster_rows: list[dict[str, Any]] = []
    fraud_alert_rows: list[dict[str, Any]] = []
    fraud_cluster_ids: set[int] = set()

    for cluster_id, members in sorted(grouped.items()):
        identities = sorted({member["claimed_identity"] for member in members})
        decision = "possible_identity_fraud" if len(identities) > 1 else "normal"
        cluster_row = {
            "cluster_id": cluster_id,
            "size": len(members),
            "identity_count": len(identities),
            "claimed_identities": "|".join(identities),
            "decision": decision,
        }
        cluster_rows.append(cluster_row)
        if decision == "possible_identity_fraud":
            fraud_cluster_ids.add(cluster_id)
            fraud_alert_rows.append(cluster_row)

    for row in rows:
        cluster_id = int(row["cluster_id"])
        if cluster_id < 0:
            row["decision"] = "noise_unclustered"
        elif cluster_id in fraud_cluster_ids:
            row["decision"] = "possible_identity_fraud"
        else:
            row["decision"] = "normal"

    return cluster_rows, fraud_alert_rows


def _reject_row(record: ImageRecord, reason: str) -> dict[str, Any]:
    return {
        "claimed_identity": record.claimed_identity,
        "image_id": record.image_id,
        "path": record.path,
        "status": "rejected",
        "cluster_id": "",
        "cluster_probability": "",
        "decision": reason,
        "face_score": "",
        "face_width": "",
        "face_height": "",
        "blur_score": "",
        "brightness": "",
    }


def _quality_fields(quality: Any) -> dict[str, Any]:
    return {
        "face_score": round(quality.face_score, 6),
        "face_width": quality.face_width,
        "face_height": quality.face_height,
        "blur_score": round(quality.blur_score, 6),
        "brightness": round(quality.brightness, 6),
    }


def _enrollment_fieldnames() -> list[str]:
    return [
        "claimed_identity",
        "image_id",
        "path",
        "status",
        "cluster_id",
        "cluster_probability",
        "decision",
        "face_score",
        "face_width",
        "face_height",
        "blur_score",
        "brightness",
    ]


def _cluster_fieldnames() -> list[str]:
    return ["cluster_id", "size", "identity_count", "claimed_identities", "decision"]
