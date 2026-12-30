"""Tests for statistical baseline, Isolation Forest, LOF, and method comparison."""

from __future__ import annotations

from campaign_auditor.data import generate_synthetic_dataset, prepare_posts_dataframe
from campaign_auditor.metric_analysis import (
    compare_anomaly_methods,
    compute_creator_metrics,
    run_isolation_forest,
    run_lof,
    run_statistical_analysis,
)


def test_normal_creator_has_normal_statistical_status() -> None:
    df = generate_synthetic_dataset()
    steady = df[df["creator_id"] == "creator_fitness_steady"]
    m_res = compute_creator_metrics(prepare_posts_dataframe(steady).df)
    stat_res = run_statistical_analysis(m_res.posts_df)
    assert stat_res.status == "normal"
    assert len(stat_res.anomalies) == 0


def test_erratic_engagement_detected_without_fraud_accusation() -> None:
    df = generate_synthetic_dataset()
    erratic = df[df["creator_id"] == "creator_beauty_erratic"]
    m_res = compute_creator_metrics(prepare_posts_dataframe(erratic).df)

    stat_res = run_statistical_analysis(m_res.posts_df)
    if_res = run_isolation_forest(m_res.posts_df)
    lof_res = run_lof(m_res.posts_df)
    comp = compare_anomaly_methods(stat_res, if_res, lof_res)

    assert stat_res.status == "review"
    assert len(stat_res.flagged_post_ids) >= 1
    assert len(comp["consensus_flagged_2_of_3"]) >= 1
    for anomaly in stat_res.anomalies:
        assert "fake" not in anomaly["interpretation"].lower()
        assert "fraud" not in anomaly["interpretation"].lower()


def test_viral_post_recognized_as_viral_candidate() -> None:
    df = generate_synthetic_dataset()
    tech = df[df["creator_id"] == "creator_tech_viral"]
    m_res = compute_creator_metrics(prepare_posts_dataframe(tech).df)
    stat_res = run_statistical_analysis(m_res.posts_df)

    assert "creator_tech_viral_post_009" in stat_res.flagged_post_ids
    viral_entry = next(
        a for a in stat_res.anomalies if a["post_id"] == "creator_tech_viral_post_009"
    )
    assert viral_entry["pattern"] == "high_reach_viral_candidate"


def test_small_creator_history_returns_insufficient_data() -> None:
    df = generate_synthetic_dataset()
    small = df[df["creator_id"] == "creator_micro_small"]
    m_res = compute_creator_metrics(prepare_posts_dataframe(small).df)

    stat_res = run_statistical_analysis(m_res.posts_df)
    if_res = run_isolation_forest(m_res.posts_df)
    lof_res = run_lof(m_res.posts_df)

    assert stat_res.status == "insufficient_data"
    assert if_res.status == "insufficient_data"
    assert lof_res.status == "insufficient_data"
