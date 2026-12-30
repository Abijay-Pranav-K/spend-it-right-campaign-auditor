"""End-to-end tests for the unified CampaignAuditor engine."""

from __future__ import annotations

from campaign_auditor.auditor import audit_creator
from campaign_auditor.data import generate_synthetic_dataset, get_sample_campaigns


def test_unified_audit_for_recommended_creator() -> None:
    df = generate_synthetic_dataset()
    protein_campaign = get_sample_campaigns()[0]
    steady = df[df["creator_id"] == "creator_fitness_steady"]

    res = audit_creator("creator_fitness_steady", steady, protein_campaign)
    assert res.creator_id == "creator_fitness_steady"
    assert res.data_provenance["all_synthetic"] is True
    assert res.metric_analysis.status == "normal"
    assert res.content_analysis.relevance in ("high", "moderate")
    assert res.overall_assessment in ("recommended", "needs_review")


def test_unified_audit_for_mismatched_creator() -> None:
    df = generate_synthetic_dataset()
    protein_campaign = get_sample_campaigns()[0]
    gaming = df[df["creator_id"] == "creator_gaming_mismatch"]

    res = audit_creator("creator_gaming_mismatch", gaming, protein_campaign)
    assert res.metric_analysis.status == "normal"
    assert res.content_analysis.relevance == "low"
    assert res.overall_assessment == "low_fit"


def test_unified_audit_for_small_history_creator() -> None:
    df = generate_synthetic_dataset()
    protein_campaign = get_sample_campaigns()[0]
    small = df[df["creator_id"] == "creator_micro_small"]

    res = audit_creator("creator_micro_small", small, protein_campaign)
    assert res.metric_analysis.status == "insufficient_data"
    assert res.overall_assessment == "insufficient_data"
