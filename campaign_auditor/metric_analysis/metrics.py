"""Transparent metric calculations for creator post histories."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

RATIO_COLUMNS = [
    "engagement_rate",
    "views_to_followers",
    "likes_to_views",
    "comments_to_views",
    "shares_to_views",
]


@dataclass
class MetricComputationResult:
    """Computed per-post metrics, summary statistics, and creator context."""

    posts_df: pd.DataFrame
    summary_stats: dict[str, dict[str, float | int | None]]
    consecutive_changes: list[dict[str, Any]]
    context: dict[str, Any]
    limitations: list[str] = field(default_factory=list)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide two series safely, returning NaN where denominator <= 0 or null."""
    num = pd.to_numeric(numerator, errors="coerce")
    den = pd.to_numeric(denominator, errors="coerce")
    valid = num.notna() & den.notna() & (den > 0)
    out = pd.Series(np.nan, index=numerator.index, dtype="float64")
    out.loc[valid] = num.loc[valid] / den.loc[valid]
    return out


def _classify_creator_tier(median_followers: float | None) -> str:
    if median_followers is None or np.isnan(median_followers):
        return "unknown"
    if median_followers < 10_000:
        return "nano (<10k)"
    if median_followers < 100_000:
        return "micro (10k-100k)"
    if median_followers < 500_000:
        return "mid_tier (100k-500k)"
    return "macro (>=500k)"


def _summarize_series(series: pd.Series) -> dict[str, float | int | None]:
    valid = pd.to_numeric(series, errors="coerce").dropna()
    count = int(len(valid))
    if count == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "cv": None,
            "min": None,
            "max": None,
            "iqr": None,
        }
    mean_val = float(valid.mean())
    median_val = float(valid.median())
    std_val = float(valid.std(ddof=1)) if count >= 2 else 0.0
    cv_val = float(std_val / mean_val) if mean_val > 0 else None
    q75, q25 = np.percentile(valid, [75, 25]) if count >= 2 else (float(valid.iloc[0]), float(valid.iloc[0]))
    return {
        "count": count,
        "mean": round(mean_val, 6),
        "median": round(median_val, 6),
        "std": round(std_val, 6),
        "cv": round(cv_val, 6) if cv_val is not None else None,
        "min": round(float(valid.min()), 6),
        "max": round(float(valid.max()), 6),
        "iqr": round(float(q75 - q25), 6),
    }


def compute_creator_metrics(df: pd.DataFrame) -> MetricComputationResult:
    """Calculate per-post engagement ratios, summary statistics, and consecutive changes.

    Args:
        df: Cleaned DataFrame of posts for a single creator (sorted chronologically).

    Returns:
        MetricComputationResult containing enriched DataFrame, summary stats, and context.
    """
    work = df.copy()
    limitations: list[str] = []

    if work.empty:
        return MetricComputationResult(
            posts_df=work,
            summary_stats={},
            consecutive_changes=[],
            context={"post_count": 0, "creator_size_tier": "unknown"},
            limitations=["No posts provided for metric computation."],
        )

    # Sort chronologically if published_at is present.
    if "published_at" in work.columns:
        work = work.sort_values(by=["published_at", "post_id"], na_position="last").reset_index(drop=True)

    # Engagement numerator: likes + comments + shares (treating missing shares as 0, tracked separately).
    shares_available = work["shares"].notna()
    shares_for_er = work["shares"].fillna(0.0)
    total_interactions = work["likes"].fillna(0.0) + work["comments"].fillna(0.0) + shares_for_er
    # If both likes and comments are missing, engagement is undefined (NaN).
    no_interactions_data = work["likes"].isna() & work["comments"].isna()
    total_interactions = total_interactions.mask(no_interactions_data, np.nan)

    work["engagement_rate"] = _safe_divide(total_interactions, work["views"])
    work["views_to_followers"] = _safe_divide(work["views"], work["followers"])
    work["likes_to_views"] = _safe_divide(work["likes"], work["views"])
    work["comments_to_views"] = _safe_divide(work["comments"], work["views"])
    work["shares_to_views"] = _safe_divide(work["shares"], work["views"])

    if not shares_available.all():
        missing_shares = int((~shares_available).sum())
        limitations.append(
            f"Share counts were unavailable for {missing_shares}/{len(work)} posts; "
            "engagement_rate was calculated from likes + comments for those posts."
        )

    summary_stats: dict[str, dict[str, float | int | None]] = {}
    for col in ["views", "likes", "comments", "shares", "followers"] + RATIO_COLUMNS:
        if col in work.columns:
            summary_stats[col] = _summarize_series(work[col])

    # Consecutive post performance changes.
    consecutive_changes: list[dict[str, Any]] = []
    for idx in range(1, len(work)):
        prev_row = work.iloc[idx - 1]
        curr_row = work.iloc[idx]
        views_pct = None
        if pd.notna(prev_row["views"]) and pd.notna(curr_row["views"]) and prev_row["views"] > 0:
            views_pct = round(float((curr_row["views"] - prev_row["views"]) / prev_row["views"]), 4)
        er_diff = None
        if pd.notna(prev_row["engagement_rate"]) and pd.notna(curr_row["engagement_rate"]):
            er_diff = round(float(curr_row["engagement_rate"] - prev_row["engagement_rate"]), 6)

        consecutive_changes.append(
            {
                "from_post_id": prev_row.get("post_id"),
                "to_post_id": curr_row.get("post_id"),
                "views_pct_change": views_pct,
                "engagement_rate_diff": er_diff,
            }
        )

    # Creator context: size tier, posting cadence, platform diversity.
    valid_followers = work["followers"].dropna()
    median_followers = float(valid_followers.median()) if len(valid_followers) > 0 else None

    cadence_days = None
    if "published_at" in work.columns:
        valid_dates = work["published_at"].dropna().sort_values()
        if len(valid_dates) >= 2:
            diffs = valid_dates.diff().dropna().dt.total_seconds() / 86400.0
            if len(diffs) > 0:
                cadence_days = round(float(diffs.median()), 2)

    if len(work) < 5:
        limitations.append(
            f"Limited history ({len(work)} posts): statistical baselines and variability estimates have low power."
        )

    context = {
        "post_count": int(len(work)),
        "median_followers": round(median_followers, 1) if median_followers is not None else None,
        "creator_size_tier": _classify_creator_tier(median_followers),
        "median_posting_interval_days": cadence_days,
        "platforms": sorted(work["platform"].dropna().astype(str).unique().tolist()),
        "categories": sorted(work["content_category"].dropna().astype(str).unique().tolist()),
    }

    return MetricComputationResult(
        posts_df=work,
        summary_stats=summary_stats,
        consecutive_changes=consecutive_changes,
        context=context,
        limitations=limitations,
    )
