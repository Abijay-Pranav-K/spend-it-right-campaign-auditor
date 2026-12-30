"""Data loader, schema validator, deduplicator, and provenance tracker.

Handles missing values, duplicate records, limited post histories, and
strictly preserves timestamps and data provenance (real vs. synthetic).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "creator_id",
    "post_id",
    "published_at",
    "followers",
    "views",
    "likes",
    "comments",
    "shares",
    "caption",
    "content_category",
    "platform",
    "collected_at",
]

NUMERIC_COLUMNS = ["followers", "views", "likes", "comments", "shares"]


@dataclass
class DataLoadResult:
    """Container for cleaned post data and data-quality diagnostics."""

    df: pd.DataFrame
    total_raw_rows: int
    duplicates_removed: int
    missing_value_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    provenance_summary: dict[str, Any] = field(default_factory=dict)


def prepare_posts_dataframe(
    records: pd.DataFrame | Iterable[dict[str, Any]],
    default_provenance: str = "unspecified_external_input",
    default_is_synthetic: bool = False,
) -> DataLoadResult:
    """Validate, clean, deduplicate, and sort creator post records.

    Args:
        records: DataFrame or iterable of post dictionaries.
        default_provenance: Provenance label used if ``data_provenance`` is absent.
        default_is_synthetic: Fallback flag if ``is_synthetic`` is absent.

    Returns:
        DataLoadResult with cleaned DataFrame and data-quality metadata.
    """
    raw_df = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    total_raw_rows = len(raw_df)
    warnings: list[str] = []

    if raw_df.empty:
        empty_cols = REQUIRED_COLUMNS + ["is_synthetic", "data_provenance"]
        return DataLoadResult(
            df=pd.DataFrame(columns=empty_cols),
            total_raw_rows=0,
            duplicates_removed=0,
            missing_value_counts={},
            warnings=["Input dataset is empty; no posts available for analysis."],
            provenance_summary={"is_synthetic": default_is_synthetic, "sources": []},
        )

    # Ensure all schema columns exist so downstream modules can rely on them.
    for col in REQUIRED_COLUMNS:
        if col not in raw_df.columns:
            raw_df[col] = np.nan
            warnings.append(f"Column '{col}' was missing from input and filled with null values.")

    if "is_synthetic" not in raw_df.columns:
        raw_df["is_synthetic"] = default_is_synthetic
    else:
        raw_df["is_synthetic"] = raw_df["is_synthetic"].fillna(default_is_synthetic).astype(bool)

    if "data_provenance" not in raw_df.columns:
        raw_df["data_provenance"] = default_provenance
    else:
        raw_df["data_provenance"] = raw_df["data_provenance"].fillna(default_provenance).astype(str)

    # Normalize string identifiers and text columns.
    for str_col in ["creator_id", "post_id", "platform", "content_category"]:
        raw_df[str_col] = raw_df[str_col].where(raw_df[str_col].notna(), None)
        raw_df[str_col] = raw_df[str_col].apply(lambda v: str(v).strip() if v is not None else None)

    raw_df["caption"] = raw_df["caption"].fillna("").astype(str)

    # Parse timestamps while preserving original NaT for invalid/missing dates.
    for ts_col in ["published_at", "collected_at"]:
        raw_df[ts_col] = pd.to_datetime(raw_df[ts_col], errors="coerce", utc=True)

    # Coerce numeric metric columns; negative values are invalid and set to NaN.
    for num_col in NUMERIC_COLUMNS:
        raw_df[num_col] = pd.to_numeric(raw_df[num_col], errors="coerce")
        neg_mask = raw_df[num_col] < 0
        if neg_mask.any():
            warnings.append(
                f"Found {int(neg_mask.sum())} negative value(s) in '{num_col}'; treated as missing."
            )
            raw_df.loc[neg_mask, num_col] = np.nan

    # Deduplicate by (creator_id, post_id) keeping the most recently collected record.
    raw_df = raw_df.sort_values(
        by=["collected_at", "published_at"],
        ascending=[True, True],
        na_position="first",
    )
    before_dedup = len(raw_df)
    has_post_id = raw_df["post_id"].notna() & (raw_df["post_id"] != "")
    if has_post_id.all():
        dedup_df = raw_df.drop_duplicates(subset=["creator_id", "post_id"], keep="last")
    else:
        # If some rows lack post_id, deduplicate only rows that have a post_id.
        with_id = raw_df[has_post_id].drop_duplicates(subset=["creator_id", "post_id"], keep="last")
        without_id = raw_df[~has_post_id]
        dedup_df = pd.concat([with_id, without_id], ignore_index=True)
        warnings.append("Some records lacked 'post_id'; duplicate detection was partial.")

    duplicates_removed = before_dedup - len(dedup_df)
    if duplicates_removed > 0:
        warnings.append(f"Removed {duplicates_removed} duplicate post record(s) by (creator_id, post_id).")

    # Sort chronologically per creator for consecutive-post analysis.
    dedup_df = dedup_df.sort_values(
        by=["creator_id", "published_at", "post_id"],
        ascending=[True, True, True],
        na_position="last",
    ).reset_index(drop=True)

    missing_counts = {
        col: int(dedup_df[col].isna().sum())
        for col in REQUIRED_COLUMNS
        if dedup_df[col].isna().sum() > 0
    }
    # Also count empty captions as missing caption information.
    empty_captions = int((dedup_df["caption"].str.strip() == "").sum())
    if empty_captions > 0:
        missing_counts["caption_empty"] = empty_captions

    provenance_summary = {
        "contains_synthetic_data": bool(dedup_df["is_synthetic"].any()),
        "all_synthetic": bool(dedup_df["is_synthetic"].all()),
        "sources": sorted(dedup_df["data_provenance"].dropna().unique().tolist()),
    }

    return DataLoadResult(
        df=dedup_df,
        total_raw_rows=total_raw_rows,
        duplicates_removed=duplicates_removed,
        missing_value_counts=missing_counts,
        warnings=warnings,
        provenance_summary=provenance_summary,
    )


def load_creator_posts(
    path: str | Path,
    creator_id: str | None = None,
) -> DataLoadResult:
    """Load creator posts from a CSV or JSON file and apply cleaning/validation."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix == ".json":
        df = pd.read_json(file_path)
    else:
        raise ValueError(f"Unsupported dataset format '{suffix}'. Use .csv or .json.")

    if creator_id is not None and "creator_id" in df.columns:
        df = df[df["creator_id"].astype(str) == str(creator_id)]

    return prepare_posts_dataframe(
        df,
        default_provenance=f"file:{file_path.name}",
        default_is_synthetic=False,
    )
