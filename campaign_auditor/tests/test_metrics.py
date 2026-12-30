"""Tests for data loading, deduplication, missing values, and metric calculations."""

from __future__ import annotations

import pandas as pd

from campaign_auditor.data import generate_synthetic_dataset, prepare_posts_dataframe
from campaign_auditor.metric_analysis import compute_creator_metrics


def test_deduplication_keeps_latest_collected_record() -> None:
    records = [
        {
            "creator_id": "c1",
            "post_id": "p1",
            "published_at": "2026-10-01T10:00:00Z",
            "collected_at": "2026-10-02T10:00:00Z",
            "followers": 1000,
            "views": 500,
            "likes": 20,
            "comments": 2,
            "shares": 1,
            "caption": "old snapshot",
            "platform": "instagram",
        },
        {
            "creator_id": "c1",
            "post_id": "p1",
            "published_at": "2026-10-01T10:00:00Z",
            "collected_at": "2026-10-05T10:00:00Z",
            "followers": 1050,
            "views": 900,
            "likes": 45,
            "comments": 4,
            "shares": 2,
            "caption": "newer snapshot",
            "platform": "instagram",
        },
    ]
    res = prepare_posts_dataframe(records)
    assert res.duplicates_removed == 1
    assert len(res.df) == 1
    assert res.df.loc[0, "views"] == 900
    assert res.df.loc[0, "caption"] == "newer snapshot"


def test_missing_metrics_and_zero_views_handled_safely() -> None:
    records = [
        {
            "creator_id": "c2",
            "post_id": "p1",
            "published_at": "2026-10-01T10:00:00Z",
            "followers": 5000,
            "views": 0,
            "likes": 10,
            "comments": None,
            "shares": None,
            "caption": "Zero views edge case",
        },
        {
            "creator_id": "c2",
            "post_id": "p2",
            "published_at": "2026-10-03T10:00:00Z",
            "followers": 5100,
            "views": 1000,
            "likes": 50,
            "comments": 5,
            "shares": None,
            "caption": "Missing shares case",
        },
    ]
    load_res = prepare_posts_dataframe(records)
    metric_res = compute_creator_metrics(load_res.df)
    assert pd.isna(metric_res.posts_df.loc[0, "engagement_rate"])
    assert metric_res.posts_df.loc[1, "engagement_rate"] == (50 + 5) / 1000
    assert any("Share counts were unavailable" in lim for lim in metric_res.limitations)
    assert metric_res.context["creator_size_tier"] == "nano (<10k)"


def test_creator_size_tiers_and_consecutive_changes() -> None:
    df = generate_synthetic_dataset()
    tech_df = df[df["creator_id"] == "creator_tech_viral"]
    load_res = prepare_posts_dataframe(tech_df)
    metric_res = compute_creator_metrics(load_res.df)

    assert metric_res.context["creator_size_tier"] == "mid_tier (100k-500k)"
    assert len(metric_res.consecutive_changes) == len(tech_df) - 1
    assert metric_res.summary_stats["engagement_rate"]["median"] is not None
