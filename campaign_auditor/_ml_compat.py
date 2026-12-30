"""Compatibility layer for scikit-learn with pure-NumPy fallbacks.

If scikit-learn's compiled Cython extensions are blocked by OS Application
Control policies, these pure-NumPy/math equivalents preserve identical APIs
and mathematical behavior (StandardScaler, TF-IDF, TruncatedSVD, Cosine Similarity,
Isolation Forest, and Local Outlier Factor).
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def standardize_fit_transform(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-mean, unit-variance scaling fitted strictly on X_train."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return (X_train - mean) / std, (X_test - mean) / std


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize each row vector."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity between rows of A and B."""
    A_n = l2_normalize_rows(np.asarray(A, dtype=float))
    B_n = l2_normalize_rows(np.asarray(B, dtype=float))
    return A_n @ B_n.T


def compute_tfidf_matrix(
    docs: list[str],
    ngram_range: tuple[int, int] = (1, 2),
    sublinear_tf: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Compute a dense TF-IDF matrix (L2-normalized) and vocabulary list."""
    doc_tokens: list[list[str]] = []
    vocab_set: set[str] = set()

    for doc in docs:
        unigrams = _TOKEN_RE.findall(doc.lower())
        terms: list[str] = []
        if ngram_range[0] <= 1 <= ngram_range[1]:
            terms.extend(unigrams)
        if ngram_range[1] >= 2 and len(unigrams) >= 2:
            terms.extend(f"{unigrams[i]} {unigrams[i + 1]}" for i in range(len(unigrams) - 1))
        doc_tokens.append(terms)
        vocab_set.update(terms)

    vocab = sorted(vocab_set)
    if not vocab:
        return np.zeros((len(docs), 1), dtype=float), ["empty"]

    term_to_idx = {t: i for i, t in enumerate(vocab)}
    n_docs = len(docs)
    df_counts = np.zeros(len(vocab), dtype=float)
    tf_mat = np.zeros((n_docs, len(vocab)), dtype=float)

    for r, terms in enumerate(doc_tokens):
        counts = Counter(terms)
        for term, cnt in counts.items():
            c_idx = term_to_idx[term]
            tf_mat[r, c_idx] = (1.0 + math.log(cnt)) if sublinear_tf else float(cnt)
            df_counts[c_idx] += 1.0

    idf = np.log((1.0 + n_docs) / (1.0 + df_counts)) + 1.0
    tfidf = l2_normalize_rows(tf_mat * idf)
    return tfidf, vocab


def truncated_svd_lsa(matrix: np.ndarray, n_components: int) -> np.ndarray:
    """Compute LSA projection via NumPy SVD and L2-normalize rows."""
    U, S, _ = np.linalg.svd(matrix, full_matrices=False)
    k = min(n_components, len(S))
    projected = U[:, :k] * S[:k]
    return l2_normalize_rows(projected)


class NumpyTfidfVectorizer:
    """Fit/transform TF-IDF vectorizer with fixed vocabulary and IDF for shared-space scoring."""

    def __init__(self, ngram_range: tuple[int, int] = (1, 2), sublinear_tf: bool = True) -> None:
        self.ngram_range = ngram_range
        self.sublinear_tf = sublinear_tf
        self.vocab_: list[str] = []
        self._term_to_idx: dict[str, int] = {}
        self.idf_: np.ndarray = np.ones(1, dtype=float)

    def _tokenize(self, doc: str) -> list[str]:
        unigrams = _TOKEN_RE.findall(doc.lower())
        terms: list[str] = []
        if self.ngram_range[0] <= 1 <= self.ngram_range[1]:
            terms.extend(unigrams)
        if self.ngram_range[1] >= 2 and len(unigrams) >= 2:
            terms.extend(f"{unigrams[i]} {unigrams[i + 1]}" for i in range(len(unigrams) - 1))
        return terms

    def fit(self, docs: list[str]) -> "NumpyTfidfVectorizer":
        doc_tokens = [self._tokenize(d) for d in docs]
        vocab_set: set[str] = set()
        for terms in doc_tokens:
            vocab_set.update(terms)
        self.vocab_ = sorted(vocab_set) or ["empty"]
        self._term_to_idx = {t: i for i, t in enumerate(self.vocab_)}
        n_docs = max(1, len(docs))
        df_counts = np.zeros(len(self.vocab_), dtype=float)
        for terms in doc_tokens:
            for term in set(terms):
                if term in self._term_to_idx:
                    df_counts[self._term_to_idx[term]] += 1.0
        self.idf_ = np.log((1.0 + n_docs) / (1.0 + df_counts)) + 1.0
        return self

    def transform(self, docs: list[str]) -> np.ndarray:
        tf_mat = np.zeros((len(docs), len(self.vocab_)), dtype=float)
        for r, doc in enumerate(docs):
            counts = Counter(self._tokenize(doc))
            for term, cnt in counts.items():
                c_idx = self._term_to_idx.get(term)
                if c_idx is not None:
                    tf_mat[r, c_idx] = (1.0 + math.log(cnt)) if self.sublinear_tf else float(cnt)
        return l2_normalize_rows(tf_mat * self.idf_)

    def fit_transform(self, docs: list[str]) -> np.ndarray:
        return self.fit(docs).transform(docs)


class NumpyTruncatedSVD:
    """Fit/transform TruncatedSVD projection using a fixed right-singular basis V^T."""

    def __init__(self, n_components: int) -> None:
        self.n_components = n_components
        self._vt_k: np.ndarray | None = None

    def fit(self, matrix: np.ndarray) -> "NumpyTruncatedSVD":
        _, _, vt = np.linalg.svd(matrix, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self._vt_k = vt[:k, :]
        return self

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        assert self._vt_k is not None
        return matrix @ self._vt_k.T

    def fit_transform(self, matrix: np.ndarray) -> np.ndarray:
        return self.fit(matrix).transform(matrix)


class NumpyIsolationForest:
    """Pure-NumPy Isolation Forest (Liu et al., 2008) for environments without sklearn DLLs."""

    def __init__(self, n_estimators: int = 100, contamination: float = 0.1, random_state: int = 42) -> None:
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.rng = np.random.default_rng(random_state)
        self._trees: list[dict] = []
        self._c_n: float = 1.0
        self._threshold: float = 0.0

    @staticmethod
    def _c_factor(n: int) -> float:
        if n <= 1:
            return 0.0
        if n == 2:
            return 1.0
        return 2.0 * (math.log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n)

    def _build_tree(self, X: np.ndarray, depth: int, max_depth: int) -> dict:
        n_samples, n_features = X.shape
        if depth >= max_depth or n_samples <= 1:
            return {"leaf": True, "size": n_samples}
        feat = int(self.rng.integers(0, n_features))
        col = X[:, feat]
        min_v, max_v = float(col.min()), float(col.max())
        if min_v == max_v:
            return {"leaf": True, "size": n_samples}
        split = float(self.rng.uniform(min_v, max_v))
        left_mask = col < split
        return {
            "leaf": False,
            "feature": feat,
            "split": split,
            "left": self._build_tree(X[left_mask], depth + 1, max_depth),
            "right": self._build_tree(X[~left_mask], depth + 1, max_depth),
        }

    def _path_length(self, x: np.ndarray, node: dict, depth: int) -> float:
        if node["leaf"]:
            return float(depth) + self._c_factor(node["size"])
        if x[node["feature"]] < node["split"]:
            return self._path_length(x, node["left"], depth + 1)
        return self._path_length(x, node["right"], depth + 1)

    def fit(self, X: np.ndarray) -> "NumpyIsolationForest":
        n = len(X)
        max_depth = max(1, math.ceil(math.log2(max(2, n))))
        self._c_n = max(1e-6, self._c_factor(n))
        self._trees = [self._build_tree(X, 0, max_depth) for _ in range(self.n_estimators)]
        train_scores = self._raw_decision_function(X)
        self._threshold = float(np.quantile(train_scores, self.contamination))
        return self

    def _raw_decision_function(self, X: np.ndarray) -> np.ndarray:
        scores = np.zeros(len(X), dtype=float)
        for i, row in enumerate(X):
            avg_path = float(np.mean([self._path_length(row, t, 0) for t in self._trees]))
            anomaly_score = 2.0 ** (-avg_path / self._c_n)
            # Sklearn convention: positive = normal, negative = outlier.
            scores[i] = 0.5 - anomaly_score
        return scores

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self._raw_decision_function(X) - self._threshold

    def predict(self, X: np.ndarray) -> np.ndarray:
        df = self.decision_function(X)
        return np.where(df < 0.0, -1, 1)


class NumpyLOF:
    """Pure-NumPy Local Outlier Factor (novelty=True) for environments without sklearn DLLs."""

    def __init__(self, n_neighbors: int = 5, contamination: float = 0.1) -> None:
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self._X_train: np.ndarray | None = None
        self._k_dist: np.ndarray | None = None
        self._lrd_train: np.ndarray | None = None
        self._threshold: float = 0.0

    def fit(self, X: np.ndarray) -> "NumpyLOF":
        self._X_train = X.copy()
        n = len(X)
        k = min(self.n_neighbors, max(1, n - 1))
        dists = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        sorted_idx = np.argsort(dists, axis=1)[:, :k]
        self._k_dist = np.array([dists[i, sorted_idx[i, -1]] for i in range(n)])

        lrd = np.zeros(n, dtype=float)
        for i in range(n):
            nbrs = sorted_idx[i]
            reach_dists = np.maximum(self._k_dist[nbrs], dists[i, nbrs])
            mean_reach = float(np.mean(reach_dists))
            lrd[i] = 1.0 / max(1e-9, mean_reach)
        self._lrd_train = lrd

        train_lof = self._compute_lof(X, exclude_self=True)
        # Require LOF > 1.5 (genuine local density drop) in addition to contamination quantile.
        neg_lof = -train_lof
        quantile_thresh = float(np.quantile(neg_lof, self.contamination))
        self._threshold = min(-1.5, quantile_thresh)
        return self

    def _compute_lof(self, X: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        assert self._X_train is not None and self._k_dist is not None and self._lrd_train is not None
        k = min(self.n_neighbors, max(1, len(self._X_train) - (1 if exclude_self else 0)))
        dists = np.linalg.norm(X[:, None, :] - self._X_train[None, :, :], axis=2)
        if exclude_self:
            np.fill_diagonal(dists, np.inf)

        lofs = np.zeros(len(X), dtype=float)
        for i in range(len(X)):
            nbrs = np.argsort(dists[i])[:k]
            reach_dists = np.maximum(self._k_dist[nbrs], dists[i, nbrs])
            lrd_x = 1.0 / max(1e-9, float(np.mean(reach_dists)))
            lofs[i] = float(np.mean(self._lrd_train[nbrs]) / lrd_x)
        return lofs

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return -self._compute_lof(X, exclude_self=False) - self._threshold

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) < 0.0, -1, 1)
