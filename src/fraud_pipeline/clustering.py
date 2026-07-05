from __future__ import annotations

from dataclasses import dataclass

import hdbscan
import numpy as np

from .config import ClusterConfig


@dataclass(frozen=True)
class ClusterResult:
    labels: np.ndarray
    probabilities: np.ndarray


def cluster_embeddings(embeddings: np.ndarray, config: ClusterConfig) -> ClusterResult:
    if len(embeddings) == 0:
        return ClusterResult(labels=np.array([], dtype=int), probabilities=np.array([], dtype=float))

    if len(embeddings) < config.min_cluster_size:
        labels = np.full(len(embeddings), -1, dtype=int)
        probabilities = np.zeros(len(embeddings), dtype=float)
        return ClusterResult(labels=labels, probabilities=probabilities)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=config.min_cluster_size,
        min_samples=config.min_samples,
        metric=config.metric,
        cluster_selection_epsilon=config.cluster_selection_epsilon,
    )
    labels = clusterer.fit_predict(embeddings)
    probabilities = getattr(clusterer, "probabilities_", np.zeros(len(embeddings), dtype=float))
    return ClusterResult(labels=labels, probabilities=probabilities)
