"""Content-Brand Suitability Analysis modules."""

from .classification import TopicClassificationResult, analyze_topics_and_suitability
from .embeddings import EmbeddingResult, TextEmbedder
from .preprocessing import PreprocessedText, preprocess_caption, preprocess_corpus
from .similarity import SimilarityResult, compute_batch_campaign_similarity, compute_campaign_similarity

__all__ = [
    "PreprocessedText",
    "preprocess_caption",
    "preprocess_corpus",
    "EmbeddingResult",
    "TextEmbedder",
    "SimilarityResult",
    "compute_campaign_similarity",
    "compute_batch_campaign_similarity",
    "TopicClassificationResult",
    "analyze_topics_and_suitability",
]
