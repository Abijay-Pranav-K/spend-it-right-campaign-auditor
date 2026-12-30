"""Data loading, validation, deduplication, and synthetic demonstration data."""

from .loader import DataLoadResult, load_creator_posts, prepare_posts_dataframe
from .synthetic_data import generate_synthetic_dataset, get_sample_campaigns

__all__ = [
    "DataLoadResult",
    "load_creator_posts",
    "prepare_posts_dataframe",
    "generate_synthetic_dataset",
    "get_sample_campaigns",
]
