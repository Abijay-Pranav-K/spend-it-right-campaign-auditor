"""Text preprocessing for creator captions and campaign briefs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Compact English stopword list to avoid external NLTK corpus downloads.
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "doing", "done", "for", "from", "had",
        "has", "have", "having", "he", "her", "here", "hers", "him", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "just", "me", "more", "most",
        "my", "no", "not", "now", "of", "on", "or", "our", "out", "over", "own",
        "re", "s", "same", "she", "should", "so", "some", "such", "t", "than",
        "that", "the", "their", "theirs", "them", "then", "there", "these", "they",
        "this", "those", "through", "to", "too", "under", "up", "very", "was",
        "we", "were", "what", "when", "where", "which", "while", "who", "whom",
        "why", "will", "with", "you", "your", "yours",
    }
)

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
MENTION_RE = re.compile(r"@([A-Za-z0-9_.]+)")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")


@dataclass
class PreprocessedText:
    """Cleaned text representation with extracted hashtags and tokens."""

    original: str
    cleaned: str
    hashtags: list[str] = field(default_factory=list)
    tokens: list[str] = field(default_factory=list)


def preprocess_caption(text: str | None) -> PreprocessedText:
    """Normalize a caption or brief while preserving hashtag topic signals."""
    raw = (text or "").strip()
    if not raw:
        return PreprocessedText(original="", cleaned="", hashtags=[], tokens=[])

    hashtags = [m.lower() for m in HASHTAG_RE.findall(raw)]
    no_urls = URL_RE.sub(" ", raw)
    no_mentions = MENTION_RE.sub(" ", no_urls)
    # Keep hashtag word content while removing '#'.
    no_hash_symbol = no_mentions.replace("#", " ")
    lowered = no_hash_symbol.lower()
    alnum_only = NON_ALNUM_RE.sub(" ", lowered)

    tokens = [
        tok for tok in alnum_only.split() if len(tok) > 1 and tok not in STOPWORDS
    ]
    cleaned = " ".join(tokens)
    return PreprocessedText(
        original=raw,
        cleaned=cleaned,
        hashtags=hashtags,
        tokens=tokens,
    )


def preprocess_corpus(texts: list[str | None]) -> list[PreprocessedText]:
    """Preprocess a list of captions or documents."""
    return [preprocess_caption(t) for t in texts]
