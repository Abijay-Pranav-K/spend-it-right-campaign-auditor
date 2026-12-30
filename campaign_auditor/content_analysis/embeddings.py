"""Pluggable text embedding module.

Uses ``sentence_transformers`` if installed and loadable; otherwise falls back
cleanly to L2-normalized TF-IDF + TruncatedSVD (Latent Semantic Analysis) and
explicitly records which backend was used.

Supports ``fit()`` + ``transform()`` so multiple creators and a campaign brief
can be projected into the exact same TF-IDF vocabulary and SVD latent space.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from campaign_auditor._ml_compat import (
    NumpyTfidfVectorizer,
    NumpyTruncatedSVD,
    l2_normalize_rows,
)

try:
    from sklearn.decomposition import TruncatedSVD as _SklearnSVD
    from sklearn.feature_extraction.text import TfidfVectorizer as _SklearnTfidf
    from sklearn.preprocessing import normalize as _sklearn_normalize
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


@dataclass
class EmbeddingResult:
    """Embeddings matrix and metadata about the model/backend used."""

    vectors: np.ndarray
    backend_used: Literal["sentence_transformers", "tfidf_lsa", "tfidf_only"]
    model_name: str
    limitations: list[str] = field(default_factory=list)


class TextEmbedder:
    """Generates normalized vector embeddings for campaign briefs and captions."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        prefer_sentence_transformers: bool = True,
        lsa_components: int = 12,
    ) -> None:
        self.model_name = model_name
        self.prefer_sentence_transformers = prefer_sentence_transformers
        self.lsa_components = lsa_components
        self._st_model = None
        self._st_checked = False

        # Fitted state for shared-space TF-IDF / LSA transformations.
        self._is_fitted: bool = False
        self._vectorizer = None
        self._svd = None
        self._backend_used: Literal["sentence_transformers", "tfidf_lsa", "tfidf_only"] = "tfidf_only"
        self._fitted_model_name: str = "none"
        self._fitted_limitations: list[str] = []

    @property
    def is_fitted(self) -> bool:
        """Return True if the embedder has been fitted to a shared corpus."""
        return self._is_fitted

    def _try_load_sentence_transformer(self) -> bool:
        if self._st_checked:
            return self._st_model is not None
        self._st_checked = True
        if not self.prefer_sentence_transformers:
            return False
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._st_model = SentenceTransformer(self.model_name)
            return True
        except Exception:
            self._st_model = None
            return False

    def fit(self, corpus: list[str]) -> "TextEmbedder":
        """Fit TF-IDF vocabulary and optional SVD latent space on a shared corpus."""
        non_empty = [t if t.strip() else "empty" for t in corpus] or ["empty"]

        if self._try_load_sentence_transformer() and self._st_model is not None:
            self._backend_used = "sentence_transformers"
            self._fitted_model_name = self.model_name
            self._fitted_limitations = []
            self._is_fitted = True
            return self

        if _HAS_SKLEARN:
            vectorizer = _SklearnTfidf(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
            tfidf_matrix = vectorizer.fit_transform(non_empty)
            n_samples, n_features = tfidf_matrix.shape
            self._vectorizer = vectorizer
            self._svd = None

            if n_samples >= 4 and n_features >= 8:
                n_comp = min(self.lsa_components, max(2, n_samples // 3), n_features - 1)
                if n_comp >= 2:
                    svd = _SklearnSVD(n_components=n_comp, random_state=42)
                    svd.fit(tfidf_matrix)
                    self._svd = svd
                    self._backend_used = "tfidf_lsa"
                    self._fitted_model_name = f"TfidfVectorizer+TruncatedSVD(k={n_comp})"
                    self._fitted_limitations = [
                        "Using TF-IDF + LSA fallback embeddings because 'sentence-transformers' "
                        "is not active; synonym/paraphrase matching is weaker than dense neural embeddings."
                    ]
                    self._is_fitted = True
                    return self

            self._backend_used = "tfidf_only"
            self._fitted_model_name = "TfidfVectorizer(1-2gram)"
            self._fitted_limitations = [
                "Using lexical TF-IDF embeddings (small corpus or no sentence-transformers); "
                "matches exact/ngram overlap rather than deep semantic paraphrases."
            ]
            self._is_fitted = True
            return self

        vectorizer = NumpyTfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        tfidf_matrix = vectorizer.fit_transform(non_empty)
        n_samples, n_features = tfidf_matrix.shape
        self._vectorizer = vectorizer
        self._svd = None

        if n_samples >= 4 and n_features >= 8:
            n_comp = min(self.lsa_components, max(2, n_samples // 3), n_features - 1)
            if n_comp >= 2:
                svd = NumpyTruncatedSVD(n_components=n_comp)
                svd.fit(tfidf_matrix)
                self._svd = svd
                self._backend_used = "tfidf_lsa"
                self._fitted_model_name = f"NumpyTfidf+SVD(k={n_comp})"
                self._fitted_limitations = [
                    "Using TF-IDF + LSA fallback embeddings because 'sentence-transformers' "
                    "is not active; synonym/paraphrase matching is weaker than dense neural embeddings."
                ]
                self._is_fitted = True
                return self

        self._backend_used = "tfidf_only"
        self._fitted_model_name = "NumpyTfidf(1-2gram)"
        self._fitted_limitations = [
            "Using lexical TF-IDF embeddings (small corpus or no sentence-transformers); "
            "matches exact/ngram overlap rather than deep semantic paraphrases."
        ]
        self._is_fitted = True
        return self

    def transform(self, texts: list[str]) -> EmbeddingResult:
        """Transform texts into L2-normalized vectors using the fitted representation."""
        if not texts:
            return EmbeddingResult(
                vectors=np.zeros((0, 1), dtype=float),
                backend_used="tfidf_only",
                model_name="none",
                limitations=["No texts provided for embedding."],
            )
        if not self._is_fitted:
            raise RuntimeError("TextEmbedder must be fitted before calling transform().")

        non_empty = [t if t.strip() else "empty" for t in texts]

        if self._backend_used == "sentence_transformers" and self._st_model is not None:
            vecs = self._st_model.encode(non_empty, normalize_embeddings=True)
            return EmbeddingResult(
                vectors=np.asarray(vecs, dtype=float),
                backend_used="sentence_transformers",
                model_name=self._fitted_model_name,
                limitations=[],
            )

        assert self._vectorizer is not None
        tfidf_mat = self._vectorizer.transform(non_empty)
        if self._svd is not None:
            projected = self._svd.transform(tfidf_mat)
            vectors = (
                _sklearn_normalize(projected, norm="l2")
                if _HAS_SKLEARN
                else l2_normalize_rows(projected)
            )
        else:
            if _HAS_SKLEARN:
                vectors = _sklearn_normalize(tfidf_mat, norm="l2").toarray()
            else:
                vectors = l2_normalize_rows(tfidf_mat)

        return EmbeddingResult(
            vectors=vectors,
            backend_used=self._backend_used,
            model_name=self._fitted_model_name,
            limitations=list(self._fitted_limitations),
        )

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        """Embed strings; if already fitted, reuses the fitted shared space."""
        if not texts:
            return EmbeddingResult(
                vectors=np.zeros((0, 1), dtype=float),
                backend_used="tfidf_only",
                model_name="none",
                limitations=["No texts provided for embedding."],
            )
        if not self._is_fitted:
            self.fit(texts)
        return self.transform(texts)
