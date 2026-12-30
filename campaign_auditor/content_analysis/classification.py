"""Topic extraction, keyword matching, and zero-shot-style category alignment."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from campaign_auditor._ml_compat import compute_tfidf_matrix, cosine_sim_matrix

try:
    from sklearn.feature_extraction.text import TfidfVectorizer as _SklearnTfidf
    from sklearn.metrics.pairwise import cosine_similarity as _sklearn_cosine_sim
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

from .preprocessing import preprocess_caption

CATEGORY_PROTOTYPES: dict[str, str] = {
    "fitness_wellness": "fitness workout gym running protein nutrition wellness hydration recovery",
    "consumer_tech": "tech gadgets headphones laptop desk setup review audio battery usb",
    "beauty_skincare": "skincare sunscreen spf serum cleanser makeup beauty hydrating skin",
    "sustainable_lifestyle": "sustainability eco reusable matcha farmers market lifestyle bottle",
    "gaming": "gaming esports ranked controller pcgaming rpg peripherals mouse",
    "food_cooking": "recipe cooking meal kitchen ingredients baking dinner healthy food",
    "travel_outdoors": "travel hiking outdoors trip hotel flight adventure nature",
}

CAUTION_KEYWORDS = frozenset(
    {
        "miracle",
        "cure",
        "guaranteed",
        "steroids",
        "gambling",
        "betting",
        "nsfw",
        "scam",
    }
)


@dataclass
class TopicClassificationResult:
    """Extracted creator topics, matched/missing campaign topics, and suitability notes."""

    extracted_topics: list[str] = field(default_factory=list)
    matched_topics: list[str] = field(default_factory=list)
    missing_topics: list[str] = field(default_factory=list)
    predicted_category: str = "unknown"
    category_scores: dict[str, float] = field(default_factory=dict)
    suitability_concerns: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def _extract_top_topics(captions: list[str], top_k: int = 12) -> list[str]:
    """Extract top keywords/hashtags from creator captions using TF-IDF + hashtag frequency."""
    prepped = [preprocess_caption(c) for c in captions]
    cleaned_docs = [p.cleaned for p in prepped if p.cleaned]
    if not cleaned_docs:
        return []

    hashtag_counts: Counter[str] = Counter()
    for p in prepped:
        hashtag_counts.update(p.hashtags)

    if _HAS_SKLEARN:
        vec = _SklearnTfidf(ngram_range=(1, 1), min_df=1)
        mat = vec.fit_transform(cleaned_docs)
        scores = mat.mean(axis=0).A1
        vocab = vec.get_feature_names_out()
    else:
        mat, vocab = compute_tfidf_matrix(cleaned_docs, ngram_range=(1, 1), sublinear_tf=False)
        scores = mat.mean(axis=0)
    ranked_terms = [term for _, term in sorted(zip(scores, vocab), reverse=True)]

    # Merge top hashtags and top TF-IDF terms while preserving order.
    combined: list[str] = []
    for tag, _ in hashtag_counts.most_common(top_k):
        if tag not in combined:
            combined.append(tag)
    for term in ranked_terms:
        if term not in combined:
            combined.append(term)
        if len(combined) >= top_k:
            break
    return combined[:top_k]


def analyze_topics_and_suitability(
    captions: list[str],
    required_topics: list[str] | None = None,
    brief_text: str = "",
    campaign_category: str | None = None,
    brand_safety_notes: str | None = None,
) -> TopicClassificationResult:
    """Extract creator topics, match against campaign requirements, and check suitability."""
    limitations: list[str] = []
    suitability_concerns: list[str] = []

    prepped_posts = [preprocess_caption(c) for c in captions]
    all_tokens = set()
    all_hashtags = set()
    for p in prepped_posts:
        all_tokens.update(p.tokens)
        all_hashtags.update(p.hashtags)
    creator_vocab = all_tokens | all_hashtags

    extracted_topics = _extract_top_topics(captions, top_k=12)

    # Determine target topics from explicit required_topics or fallback to brief keywords.
    target_topics = [t.strip().lower() for t in (required_topics or []) if t and t.strip()]
    if not target_topics and brief_text.strip():
        brief_prep = preprocess_caption(brief_text)
        target_topics = list(dict.fromkeys(brief_prep.tokens))[:8]
        limitations.append(
            "Explicit 'required_topics' were not provided; topics were inferred from the campaign brief."
        )

    matched_topics: list[str] = []
    missing_topics: list[str] = []
    creator_text_joined = " ".join(p.cleaned for p in prepped_posts)

    for topic in target_topics:
        topic_prep = preprocess_caption(topic)
        topic_tokens = topic_prep.tokens
        if topic_tokens:
            token_match = all(tok in creator_vocab for tok in topic_tokens)
            phrase = " ".join(topic_tokens)
            phrase_match = bool(re.search(rf"\b{re.escape(phrase)}\b", creator_text_joined))
            is_match = token_match or phrase_match
        else:
            is_match = bool(re.search(rf"\b{re.escape(topic)}\b", creator_text_joined))

        if is_match:
            matched_topics.append(topic)
        else:
            missing_topics.append(topic)

    # Zero-shot-style category alignment against prototype descriptions.
    category_scores: dict[str, float] = {}
    predicted_category = "unknown"
    if creator_text_joined.strip():
        labels = list(CATEGORY_PROTOTYPES.keys())
        proto_texts = [CATEGORY_PROTOTYPES[k] for k in labels]
        if _HAS_SKLEARN:
            vec = _SklearnTfidf(ngram_range=(1, 2), min_df=1)
            mat = vec.fit_transform([creator_text_joined] + proto_texts)
            sims = _sklearn_cosine_sim(mat[0:1], mat[1:])[0]
        else:
            mat, _ = compute_tfidf_matrix(
                [creator_text_joined] + proto_texts, ngram_range=(1, 2), sublinear_tf=False
            )
            sims = cosine_sim_matrix(mat[0:1], mat[1:])[0]
        category_scores = {lbl: round(float(s), 4) for lbl, s in zip(labels, sims)}
        predicted_category = max(category_scores, key=lambda k: category_scores[k])
        if category_scores[predicted_category] < 0.05:
            predicted_category = "other_or_general"

    if campaign_category and predicted_category not in ("unknown", "other_or_general"):
        if campaign_category.strip().lower() != predicted_category.lower():
            suitability_concerns.append(
                f"Creator content aligns most closely with '{predicted_category}', "
                f"whereas campaign category is '{campaign_category}'."
            )

    # Check for caution keywords in captions.
    found_cautions = sorted(creator_vocab & CAUTION_KEYWORDS)
    if found_cautions:
        suitability_concerns.append(
            f"Captions contain potentially sensitive/regulated terms: {', '.join(found_cautions)}."
        )

    if not brand_safety_notes:
        limitations.append("No explicit brand safety rules or exclusions were provided.")

    limitations.append(
        "Audience demographics (age, geography, gender) are unavailable from post captions alone "
        "and must be evaluated separately."
    )

    return TopicClassificationResult(
        extracted_topics=extracted_topics,
        matched_topics=matched_topics,
        missing_topics=missing_topics,
        predicted_category=predicted_category,
        category_scores=category_scores,
        suitability_concerns=suitability_concerns,
        limitations=limitations,
    )
