"""K-means network-state clustering (Section V-C, Eq. 10, Fig. 3-4).

Clusters characterize operating conditions (e.g., high latency vs healthy links);
cluster membership is NEVER treated as proof of malicious activity without
independent validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


@dataclass
class KMeansIterationResult:
    """Detailed single-iteration result matching Section VI-E calculation (2)."""

    assignments: np.ndarray
    sq_distances: np.ndarray
    inertia_before: float
    new_centroids: np.ndarray
    inertia_after: float
    assignments_after: np.ndarray
    converged: bool


def kmeans_single_iteration(points: np.ndarray, initial_centroids: np.ndarray) -> KMeansIterationResult:
    """Run exactly one assignment + centroid update + re-evaluation step (Eq. 10)."""
    X = np.asarray(points, dtype=float)
    centroids = np.asarray(initial_centroids, dtype=float)
    # Squared Euclidean distances to each centroid: shape (N, K)
    sq_dists = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    assignments = np.argmin(sq_dists, axis=1)
    inertia_before = float(np.sum(sq_dists[np.arange(len(X)), assignments]))

    new_centroids = np.zeros_like(centroids)
    for k in range(centroids.shape[0]):
        members = X[assignments == k]
        new_centroids[k] = np.mean(members, axis=0) if len(members) > 0 else centroids[k]

    sq_dists_after = np.sum((X[:, None, :] - new_centroids[None, :, :]) ** 2, axis=2)
    assignments_after = np.argmin(sq_dists_after, axis=1)
    inertia_after = float(np.sum(sq_dists_after[np.arange(len(X)), assignments_after]))
    converged = bool(np.array_equal(assignments, assignments_after))

    return KMeansIterationResult(
        assignments=assignments,
        sq_distances=sq_dists,
        inertia_before=inertia_before,
        new_centroids=new_centroids,
        inertia_after=inertia_after,
        assignments_after=assignments_after,
        converged=converged,
    )


class KMeansStateClusterer:
    """Fits K-means operating-state clusters on training telemetry only."""

    def __init__(self, n_clusters: int = 3, seed: int = 42, n_init: int = 10) -> None:
        self.n_clusters = n_clusters
        self.seed = seed
        self.n_init = n_init
        self.model = KMeans(n_clusters=n_clusters, random_state=seed, n_init=n_init)
        self._fitted = False

    def fit(self, X_train: np.ndarray) -> "KMeansStateClusterer":
        self.model.fit(X_train)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Clusterer must be fitted before predict().")
        return self.model.predict(X)

    def distances(self, X: np.ndarray) -> np.ndarray:
        """Return distance from each sample to all centroids (contextual link-state features)."""
        if not self._fitted:
            raise RuntimeError("Clusterer must be fitted before distances().")
        return self.model.transform(X)

    def one_hot(self, X: np.ndarray) -> np.ndarray:
        labels = self.predict(X)
        out = np.zeros((len(labels), self.n_clusters), dtype=float)
        out[np.arange(len(labels)), labels] = 1.0
        return out

    def augment_features(self, X: np.ndarray) -> np.ndarray:
        """Append normalized distance-to-centroid features for E2 (K-means + XGBoost)."""
        dists = self.distances(X)
        min_d = np.min(dists, axis=1, keepdims=True)
        return np.hstack([X, dists, min_d])

    def pca_projection(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return 2-D PCA coordinates of samples and centroids for Fig. 3 visualization."""
        if not self._fitted:
            raise RuntimeError("Clusterer must be fitted before pca_projection().")
        pca = PCA(n_components=2, random_state=self.seed)
        pts_2d = pca.fit_transform(X)
        centroids_2d = pca.transform(self.model.cluster_centers_)
        return pts_2d, centroids_2d

    @staticmethod
    def evaluate_k_range(
        X_train: np.ndarray,
        k_range: Sequence[int] = (2, 3, 4, 5, 6, 7, 8),
        seed: int = 42,
        n_init: int = 10,
    ) -> Dict[str, List[float]]:
        """Compute inertia (elbow) and silhouette scores on training data."""
        inertias: List[float] = []
        silhouettes: List[float] = []
        ks: List[int] = []
        for k in k_range:
            if k < 2 or k >= len(X_train):
                continue
            km = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
            labels = km.fit_predict(X_train)
            inertias.append(float(km.inertia_))
            silhouettes.append(float(silhouette_score(X_train, labels)))
            ks.append(int(k))
        return {"k": ks, "inertia": inertias, "silhouette": silhouettes}

    @staticmethod
    def attack_rate_per_cluster(cluster_ids: np.ndarray, y: np.ndarray) -> Dict[int, float]:
        """Diagnostic showing clusters != attack labels (Fig. 4)."""
        rates: Dict[int, float] = {}
        for cid in sorted(np.unique(cluster_ids)):
            mask = cluster_ids == cid
            rates[int(cid)] = float(np.mean(y[mask])) if np.any(mask) else 0.0
        return rates
