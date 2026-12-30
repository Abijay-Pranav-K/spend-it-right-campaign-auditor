"""Cosine similarity calculation between campaign brief and creator content."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from campaign_auditor._ml_compat import NumpyTfidfVectorizer, cosine_sim_matrix

try:
    from sklearn.feature_extraction.text import TfidfVectorizer as _SklearnTfidf
    from sklearn.metrics.pairwise import cosine_similarity as _sklearn_cosine_sim
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

from .embeddings import TextEmbedder
from .preprocessing import preprocess_caption


@dataclass
class SimilarityResult:
    """Interpretable similarity output between a campaign brief and creator posts."""

    relevance: str  # "high", "moderate", "low", "insufficient_data"
    similarity_score: float
    lexical_similarity_score: float
    per_post_similarities: list[dict[str, Any]] = field(default_factory=list)
    embedding_backend: str = ""
    embedding_model: str = ""
    limitations: list[str] = field(default_factory=list)


def _compute_lexical_sim(
    brief_cleaned: str,
    agg_cleaned: str,
    lexical_vectorizer: Any | None = None,
) -> float:
    """Compute lexical TF-IDF cosine similarity using a shared vectorizer if provided."""
    if lexical_vectorizer is not None:
        mat = lexical_vectorizer.transform([brief_cleaned, agg_cleaned])
    elif _HAS_SKLEARN:
        mat = _SklearnTfidf(ngram_range=(1, 2), min_df=1).fit_transform([brief_cleaned, agg_cleaned])
    else:
        mat = NumpyTfidfVectorizer(ngram_range=(1, 2), sublinear_tf=False).fit_transform(
            [brief_cleaned, agg_cleaned]
        )

    if _HAS_SKLEARN:
        sim = float(_sklearn_cosine_sim(mat[0:1], mat[1:2])[0, 0])
    else:
        sim = float(cosine_sim_matrix(mat[0:1], mat[1:2])[0, 0])
    return float(np.clip(sim, 0.0, 1.0))


def compute_campaign_similarity(
    brief_text: str,
    post_records: list[dict[str, Any]],
    embedder: TextEmbedder | None = None,
    lexical_vectorizer: Any | None = None,
) -> SimilarityResult:
    """Compute cosine similarity between a campaign brief and creator post captions.

    Args:
        brief_text: Combined campaign brief, product, and category description.
        post_records: List of dicts containing at least ``post_id`` and ``caption``.
        embedder: Optional TextEmbedder instance (if already fitted, its shared space is reused).
        lexical_vectorizer: Optional pre-fitted lexical TF-IDF vectorizer for cross-creator batching.

    Returns:
        SimilarityResult with aggregate score, per-post scores, and limitations.
    """
    prep_brief = preprocess_caption(brief_text)
    if not prep_brief.cleaned:
        return SimilarityResult(
            relevance="insufficient_data",
            similarity_score=0.0,
            lexical_similarity_score=0.0,
            limitations=["Campaign brief is empty or lacks meaningful terms."],
        )

    valid_posts = []
    for p in post_records:
        prep = preprocess_caption(str(p.get("caption", "")))
        if prep.cleaned:
            valid_posts.append((str(p.get("post_id", "")), prep))

    if not valid_posts:
        return SimilarityResult(
            relevance="insufficient_data",
            similarity_score=0.0,
            lexical_similarity_score=0.0,
            limitations=["No non-empty creator captions available for similarity analysis."],
        )

    active_embedder = embedder or TextEmbedder()
    post_texts = [prep.cleaned for _, prep in valid_posts]
    aggregated_creator_text = " ".join(post_texts)

    # Fit only on [brief] + individual posts (never double-counting aggregated_creator_text).
    if not active_embedder.is_fitted:
        active_embedder.fit([prep_brief.cleaned] + post_texts)

    # Transform brief, aggregated creator text, and individual posts in the same fitted space.
    emb_res = active_embedder.transform([prep_brief.cleaned, aggregated_creator_text] + post_texts)
    vecs = emb_res.vectors

    brief_vec = vecs[0:1]
    agg_vec = vecs[1:2]
    post_vecs = vecs[2:]

    if _HAS_SKLEARN:
        agg_sim = float(np.clip(_sklearn_cosine_sim(brief_vec, agg_vec)[0, 0], 0.0, 1.0))
        post_sims = _sklearn_cosine_sim(brief_vec, post_vecs)[0]
    else:
        agg_sim = float(np.clip(cosine_sim_matrix(brief_vec, agg_vec)[0, 0], 0.0, 1.0))
        post_sims = cosine_sim_matrix(brief_vec, post_vecs)[0]

    lexical_sim = _compute_lexical_sim(
        prep_brief.cleaned, aggregated_creator_text, lexical_vectorizer=lexical_vectorizer
    )

    per_post: list[dict[str, Any]] = []
    for (post_id, prep), sim_val in zip(valid_posts, post_sims):
        per_post.append(
            {
                "post_id": post_id,
                "cosine_similarity": round(float(np.clip(sim_val, 0.0, 1.0)), 4),
                "hashtags": prep.hashtags,
            }
        )

    # Blend aggregate similarity with mean of top-3 matching posts for robustness.
    sorted_sims = sorted([p["cosine_similarity"] for p in per_post], reverse=True)
    top_k_mean = float(np.mean(sorted_sims[: min(3, len(sorted_sims))]))
    raw_emb_score = 0.6 * agg_sim + 0.4 * top_k_mean

    # For TF-IDF + LSA on small corpora, anchor with lexical similarity
    # to avoid SVD subspace collapse inflating unrelated categories.
    if emb_res.backend_used == "tfidf_lsa":
        if lexical_sim < 0.02:
            combined_score = round(lexical_sim, 4)
        else:
            combined_score = round(0.5 * raw_emb_score + 0.5 * lexical_sim, 4)
    else:
        combined_score = round(raw_emb_score, 4)

    # Calibration thresholds depend on embedding backend.
    if emb_res.backend_used == "sentence_transformers":
        high_thresh, mod_thresh = 0.50, 0.28
    elif emb_res.backend_used == "tfidf_lsa":
        high_thresh, mod_thresh = 0.30, 0.14
    else:
        high_thresh, mod_thresh = 0.20, 0.08

    if combined_score >= high_thresh:
        relevance = "high"
    elif combined_score >= mod_thresh:
        relevance = "moderate"
    else:
        relevance = "low"

    limitations = list(emb_res.limitations)
    limitations.append(
        "Cosine similarity measures topical/lexical alignment only; it does not verify "
        "brand safety, tone, or audience demographics."
    )

    return SimilarityResult(
        relevance=relevance,
        similarity_score=combined_score,
        lexical_similarity_score=round(lexical_sim, 4),
        per_post_similarities=per_post,
        embedding_backend=emb_res.backend_used,
        embedding_model=emb_res.model_name,
        limitations=limitations,
    )


def compute_batch_campaign_similarity(
    brief_text: str,
    creators_posts: dict[str, list[dict[str, Any]]],
    embedder: TextEmbedder | None = None,
) -> dict[str, SimilarityResult]:
    """Compare multiple creators against one brief in a single shared vocabulary & SVD space."""
    prep_brief = preprocess_caption(brief_text)
    if not prep_brief.cleaned:
        return {
            cid: SimilarityResult(
                relevance="insufficient_data",
                similarity_score=0.0,
                lexical_similarity_score=0.0,
                limitations=["Campaign brief is empty or lacks meaningful terms."],
            )
            for cid in creators_posts
        }

    all_post_texts: list[str] = []
    agg_texts: list[str] = []
    for posts in creators_posts.values():
        c_texts = [
            prep.cleaned
            for p in posts
            if (prep := preprocess_caption(str(p.get("caption", "")))).cleaned
        ]
        all_post_texts.extend(c_texts)
        if c_texts:
            agg_texts.append(" ".join(c_texts))

    shared_embedder = embedder or TextEmbedder()
    shared_embedder.fit([prep_brief.cleaned] + all_post_texts)

    lex_corpus = [prep_brief.cleaned] + agg_texts
    if _HAS_SKLEARN:
        shared_lex = _SklearnTfidf(ngram_range=(1, 2), min_df=1).fit(lex_corpus)
    else:
        shared_lex = NumpyTfidfVectorizer(ngram_range=(1, 2), sublinear_tf=False).fit(lex_corpus)

    return {
        cid: compute_campaign_similarity(
            brief_text=brief_text,
            post_records=posts,
            embedder=shared_embedder,
            lexical_vectorizer=shared_lex,
        )
        for cid, posts in creators_posts.items()
    }
