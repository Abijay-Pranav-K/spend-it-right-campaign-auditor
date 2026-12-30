"""Evidence-based, non-accusatory explanation builder for Campaign Auditor."""

from __future__ import annotations

from typing import Any

from campaign_auditor.content_analysis.classification import TopicClassificationResult
from campaign_auditor.content_analysis.similarity import SimilarityResult
from campaign_auditor.metric_analysis.isolation_forest import IsolationForestResult
from campaign_auditor.metric_analysis.lof import LOFResult
from campaign_auditor.metric_analysis.metrics import MetricComputationResult
from campaign_auditor.metric_analysis.statistical_analysis import StatisticalAnalysisResult


def build_metric_evidence(
    metric_res: MetricComputationResult,
    stat_res: StatisticalAnalysisResult,
    if_res: IsolationForestResult,
    lof_res: LOFResult,
    method_comparison: dict[str, Any],
) -> list[dict[str, Any]]:
    """Create structured evidence items distinguishing normal, unusual, and uncertain findings."""
    evidence: list[dict[str, Any]] = []
    ctx = metric_res.context
    er_stats = metric_res.summary_stats.get("engagement_rate", {})
    vtf_stats = metric_res.summary_stats.get("views_to_followers", {})

    if stat_res.status == "insufficient_data":
        evidence.append(
            {
                "category": "insufficient_evidence",
                "finding": (
                    f"Creator has {ctx.get('post_count', 0)} post(s), which is below the 5-post "
                    "minimum required for statistical baseline modeling."
                ),
                "details": {"creator_size_tier": ctx.get("creator_size_tier")},
            }
        )
        return evidence

    evidence.append(
        {
            "category": "normal_observation",
            "finding": (
                f"Analyzed {ctx.get('post_count')} posts ({ctx.get('creator_size_tier')} creator). "
                f"Median engagement rate is {er_stats.get('median')} (mean={er_stats.get('mean')}, "
                f"std={er_stats.get('std')}); median views-to-followers is {vtf_stats.get('median')}."
            ),
            "details": {
                "median_posting_interval_days": ctx.get("median_posting_interval_days"),
                "platforms": ctx.get("platforms"),
            },
        }
    )

    for anomaly in stat_res.anomalies:
        evidence.append(
            {
                "category": "unusual_observation",
                "finding": f"Post '{anomaly['post_id']}' ({anomaly['pattern']}): {anomaly['interpretation']}",
                "details": anomaly["details"],
            }
        )

    consensus = method_comparison.get("consensus_flagged_2_of_3", [])
    if consensus:
        evidence.append(
            {
                "category": "unusual_observation",
                "finding": (
                    f"Multiple methods (>=2 of Statistical, Isolation Forest, LOF) flagged post(s): "
                    f"{', '.join(consensus)}. Review context (content format, promotion, or traffic source) "
                    "rather than assuming artificial engagement."
                ),
                "details": {
                    "statistical": stat_res.flagged_post_ids,
                    "isolation_forest": if_res.flagged_post_ids,
                    "lof": lof_res.flagged_post_ids,
                },
            }
        )
    elif if_res.flagged_post_ids or lof_res.flagged_post_ids:
        evidence.append(
            {
                "category": "uncertainty",
                "finding": (
                    "Multivariate detectors (Isolation Forest / LOF) flagged post(s) not flagged by "
                    "univariate statistical thresholds; this may reflect normal creative variety."
                ),
                "details": {
                    "isolation_forest": if_res.flagged_post_ids,
                    "lof": lof_res.flagged_post_ids,
                },
            }
        )

    return evidence


def build_content_evidence(
    sim_res: SimilarityResult,
    topic_res: TopicClassificationResult,
) -> list[dict[str, Any]]:
    """Create structured evidence items for content-brand suitability."""
    evidence: list[dict[str, Any]] = []

    if sim_res.relevance == "insufficient_data":
        evidence.append(
            {
                "category": "missing_information",
                "finding": "Insufficient text in campaign brief or creator captions to compute relevance.",
                "details": {},
            }
        )
        return evidence

    top_posts = sorted(
        sim_res.per_post_similarities,
        key=lambda x: x["cosine_similarity"],
        reverse=True,
    )[:3]

    evidence.append(
        {
            "category": "content_relevance",
            "finding": (
                f"Content relevance is '{sim_res.relevance}' with combined cosine similarity "
                f"{sim_res.similarity_score} (lexical={sim_res.lexical_similarity_score}, "
                f"backend={sim_res.embedding_backend})."
            ),
            "details": {
                "predicted_category": topic_res.predicted_category,
                "top_matching_posts": top_posts,
            },
        }
    )

    if topic_res.matched_topics:
        evidence.append(
            {
                "category": "normal_observation",
                "finding": f"Matched campaign topics in creator history: {', '.join(topic_res.matched_topics)}.",
                "details": {"extracted_topics": topic_res.extracted_topics},
            }
        )

    if topic_res.missing_topics:
        evidence.append(
            {
                "category": "missing_information",
                "finding": f"Campaign topics not observed in historical captions: {', '.join(topic_res.missing_topics)}.",
                "details": {},
            }
        )

    for concern in topic_res.suitability_concerns:
        evidence.append(
            {
                "category": "unusual_observation",
                "finding": concern,
                "details": {},
            }
        )

    return evidence
