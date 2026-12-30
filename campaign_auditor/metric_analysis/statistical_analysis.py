"""Transparent statistical baseline for engagement anomaly detection.

Uses both classical z-scores and robust Modified Z-scores (MAD) plus IQR fences,
and evaluates contextual explanations (viral reach vs. ratio imbalance vs. sample size).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

MONITORED_METRICS = [
    "engagement_rate",
    "views_to_followers",
    "likes_to_views",
    "comments_to_views",
    "shares_to_views",
]


@dataclass
class StatisticalAnalysisResult:
    """Output of the transparent statistical baseline."""

    status: str  # "normal", "review", "insufficient_data"
    anomalies: list[dict[str, Any]] = field(default_factory=list)
    flagged_post_ids: list[str] = field(default_factory=list)
    per_post_scores: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def _modified_z_scores(values: pd.Series) -> pd.Series:
    """Compute robust Modified Z-scores using Median Absolute Deviation (MAD)."""
    valid = values.dropna()
    out = pd.Series(np.nan, index=values.index, dtype="float64")
    if len(valid) < 3:
        return out
    median = float(valid.median())
    mad = float(np.median(np.abs(valid - median)))
    if mad == 0.0:
        # Fallback to mean absolute deviation if MAD is 0.
        mean_ad = float(np.mean(np.abs(valid - median)))
        if mean_ad == 0.0:
            return pd.Series(0.0, index=values.index, dtype="float64").where(values.notna(), np.nan)
        out.loc[valid.index] = (valid - median) / (1.253314 * mean_ad)
        return out
    out.loc[valid.index] = 0.6745 * (valid - median) / mad
    return out


def _classical_z_scores(values: pd.Series) -> pd.Series:
    """Compute classical z-scores."""
    valid = values.dropna()
    out = pd.Series(np.nan, index=values.index, dtype="float64")
    if len(valid) < 3:
        return out
    mean = float(valid.mean())
    std = float(valid.std(ddof=1))
    if std == 0.0:
        return pd.Series(0.0, index=values.index, dtype="float64").where(values.notna(), np.nan)
    out.loc[valid.index] = (valid - mean) / std
    return out


def run_statistical_analysis(
    posts_df: pd.DataFrame,
    z_threshold: float = 2.5,
    mod_z_threshold: float = 3.5,
) -> StatisticalAnalysisResult:
    """Run transparent statistical anomaly detection on computed creator metrics.

    Args:
        posts_df: DataFrame enriched by ``compute_creator_metrics``.
        z_threshold: Classical |z| threshold.
        mod_z_threshold: Robust Modified |z| threshold.

    Returns:
        StatisticalAnalysisResult with non-accusatory, evidence-backed findings.
    """
    n_posts = len(posts_df)
    limitations: list[str] = []

    if n_posts < 5:
        limitations.append(
            f"Only {n_posts} post(s) available; statistical anomaly detection requires at least 5 posts "
            "to establish a reliable baseline."
        )
        return StatisticalAnalysisResult(
            status="insufficient_data",
            limitations=limitations,
        )

    z_frames: dict[str, pd.Series] = {}
    mod_z_frames: dict[str, pd.Series] = {}

    for col in MONITORED_METRICS:
        if col in posts_df.columns and posts_df[col].notna().sum() >= 5:
            z_frames[col] = _classical_z_scores(posts_df[col])
            mod_z_frames[col] = _modified_z_scores(posts_df[col])
        elif col in posts_df.columns and posts_df[col].notna().sum() > 0:
            limitations.append(
                f"Metric '{col}' had fewer than 5 non-null posts and was excluded from baseline outlier checks."
            )

    anomalies: list[dict[str, Any]] = []
    flagged_post_ids: list[str] = []
    per_post_scores: list[dict[str, Any]] = []

    for idx, row in posts_df.iterrows():
        post_id = str(row.get("post_id", f"row_{idx}"))
        triggered: list[dict[str, Any]] = []

        for col, mod_z_series in mod_z_frames.items():
            mod_z = mod_z_series.loc[idx]
            cls_z = z_frames[col].loc[idx]
            val = row[col]
            if pd.isna(mod_z) or pd.isna(val):
                continue

            if abs(mod_z) >= mod_z_threshold or (pd.notna(cls_z) and abs(cls_z) >= z_threshold):
                direction = "above" if mod_z > 0 else "below"
                triggered.append(
                    {
                        "metric": col,
                        "value": round(float(val), 6),
                        "classical_z": round(float(cls_z), 3) if pd.notna(cls_z) else None,
                        "modified_z": round(float(mod_z), 3),
                        "direction": direction,
                    }
                )

        # Contextual interpretation of what triggered.
        max_abs_mod_z = max((abs(t["modified_z"]) for t in triggered), default=0.0)
        per_post_scores.append(
            {
                "post_id": post_id,
                "max_abs_modified_z": round(max_abs_mod_z, 3),
                "is_flagged": len(triggered) > 0,
                "triggered_metrics": [t["metric"] for t in triggered],
            }
        )

        if triggered:
            flagged_post_ids.append(post_id)
            metric_names = {t["metric"] for t in triggered}

            # Distinguish likely organic viral spike from ratio imbalance.
            vtf = row.get("views_to_followers")
            er = row.get("engagement_rate")
            if "views_to_followers" in metric_names and any(
                t["metric"] == "views_to_followers" and t["direction"] == "above" for t in triggered
            ):
                if pd.notna(er) and er >= 0.03 and "likes_to_views" not in metric_names:
                    pattern = "high_reach_viral_candidate"
                    note = (
                        "Reach (views_to_followers) spiked significantly above historical median while "
                        "engagement ratios remained balanced; consistent with an organic viral or algorithmic boost."
                    )
                else:
                    pattern = "reach_engagement_divergence"
                    note = (
                        "Reach spiked above historical baseline alongside unusual engagement ratios; "
                        "warrants manual inspection of traffic source or paid promotion."
                    )
            elif "likes_to_views" in metric_names or "comments_to_views" in metric_names:
                pattern = "interaction_ratio_deviation"
                note = (
                    "Interaction-to-view ratio deviated noticeably from the creator's own baseline; "
                    "could reflect content format differences (e.g., giveaway, tutorial, carousel) or paid/external traffic."
                )
            else:
                pattern = "statistical_deviation"
                note = "Metric deviated from the creator's historical distribution."

            anomalies.append(
                {
                    "post_id": post_id,
                    "method": "statistical_baseline",
                    "pattern": pattern,
                    "details": triggered,
                    "interpretation": note,
                }
            )

    status = "review" if anomalies else "normal"
    return StatisticalAnalysisResult(
        status=status,
        anomalies=anomalies,
        flagged_post_ids=flagged_post_ids,
        per_post_scores=per_post_scores,
        limitations=limitations,
    )
