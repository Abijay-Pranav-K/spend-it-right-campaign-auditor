"""Unified Campaign Auditor engine combining Metric Trust and Content-Brand Suitability."""

from __future__ import annotations

from typing import Any

import pandas as pd

from campaign_auditor.content_analysis import (
    TextEmbedder,
    analyze_topics_and_suitability,
    compute_campaign_similarity,
)
from campaign_auditor.data import prepare_posts_dataframe
from campaign_auditor.metric_analysis import (
    compare_anomaly_methods,
    compute_creator_metrics,
    run_isolation_forest,
    run_lof,
    run_statistical_analysis,
)

from .explanations import build_content_evidence, build_metric_evidence
from .schemas import (
    AuditRequest,
    AuditResponse,
    CampaignBriefInput,
    ContentAnalysisOutput,
    MetricAnalysisOutput,
)


class CampaignAuditor:
    """Specialist agent orchestrating independent metric and content audits."""

    def __init__(self, embedder: TextEmbedder | None = None) -> None:
        self.embedder = embedder or TextEmbedder()

    def audit(self, request: AuditRequest) -> AuditResponse:
        """Run a full, independent two-module audit and return unified structured output."""
        raw_records = [p.model_dump() for p in request.posts]
        for rec in raw_records:
            if not rec.get("creator_id"):
                rec["creator_id"] = request.creator_id

        load_res = prepare_posts_dataframe(raw_records)
        creator_df = load_res.df[load_res.df["creator_id"] == request.creator_id].copy()

        # --- Module A: Metric Trust Analysis (completely independent of brief) ---
        metric_res = compute_creator_metrics(creator_df)
        stat_res = run_statistical_analysis(metric_res.posts_df)
        if_res = run_isolation_forest(metric_res.posts_df)
        lof_res = run_lof(metric_res.posts_df)
        comparison = compare_anomaly_methods(stat_res, if_res, lof_res)

        consensus_flagged = comparison.get("consensus_flagged_2_of_3", [])
        if stat_res.status == "insufficient_data":
            metric_status = "insufficient_data"
        elif stat_res.status == "review" or len(consensus_flagged) > 0:
            metric_status = "review"
        else:
            metric_status = "normal"

        metric_limitations = list(
            dict.fromkeys(
                load_res.warnings
                + metric_res.limitations
                + stat_res.limitations
                + if_res.limitations
                + lof_res.limitations
            )
        )
        metric_evidence = build_metric_evidence(
            metric_res, stat_res, if_res, lof_res, comparison
        )

        # Build unified anomalies list across methods.
        combined_anomalies = list(stat_res.anomalies)
        for pid in consensus_flagged:
            if pid not in stat_res.flagged_post_ids:
                combined_anomalies.append(
                    {
                        "post_id": pid,
                        "method": "multivariate_consensus",
                        "pattern": "local_or_multivariate_outlier",
                        "details": [],
                        "interpretation": (
                            "Flagged by both Isolation Forest and LOF on multivariate ratio features."
                        ),
                    }
                )

        metric_output = MetricAnalysisOutput(
            status=metric_status,
            metrics={
                "context": metric_res.context,
                "summary_stats": metric_res.summary_stats,
                "consecutive_changes_count": len(metric_res.consecutive_changes),
                "consecutive_changes_sample": metric_res.consecutive_changes[-5:],
            },
            anomalies=combined_anomalies,
            method_comparison=comparison,
            evidence=metric_evidence,
            limitations=metric_limitations,
        )

        # --- Module B: Content-Brand Suitability Analysis (independent of metrics) ---
        brief_text = self._compose_brief_text(request.campaign)
        post_records = creator_df[["post_id", "caption"]].to_dict(orient="records") if not creator_df.empty else []
        captions = creator_df["caption"].tolist() if not creator_df.empty else []

        sim_res = compute_campaign_similarity(
            brief_text=brief_text,
            post_records=post_records,
            embedder=self.embedder,
        )
        topic_res = analyze_topics_and_suitability(
            captions=captions,
            required_topics=request.campaign.required_topics,
            brief_text=brief_text,
            campaign_category=request.campaign.category,
            brand_safety_notes=request.campaign.brand_safety_notes,
        )
        content_limitations = list(dict.fromkeys(sim_res.limitations + topic_res.limitations))
        content_evidence = build_content_evidence(sim_res, topic_res)

        content_output = ContentAnalysisOutput(
            relevance=sim_res.relevance,
            similarity_score=sim_res.similarity_score,
            lexical_similarity_score=sim_res.lexical_similarity_score,
            matched_topics=topic_res.matched_topics,
            missing_topics=topic_res.missing_topics,
            extracted_topics=topic_res.extracted_topics,
            predicted_category=topic_res.predicted_category,
            suitability_concerns=topic_res.suitability_concerns,
            evidence=content_evidence,
            limitations=content_limitations,
        )

        # --- Combine into overall assessment ---
        overall_assessment, overall_summary = self._combine_assessments(
            creator_id=request.creator_id,
            metric_out=metric_output,
            content_out=content_output,
        )

        provenance = {
            **load_res.provenance_summary,
            "total_raw_rows": load_res.total_raw_rows,
            "cleaned_post_count": int(len(creator_df)),
            "duplicates_removed": load_res.duplicates_removed,
            "missing_value_counts": load_res.missing_value_counts,
        }

        return AuditResponse(
            creator_id=request.creator_id,
            data_provenance=provenance,
            metric_analysis=metric_output,
            content_analysis=content_output,
            overall_assessment=overall_assessment,
            overall_summary=overall_summary,
        )

    @staticmethod
    def _compose_brief_text(campaign: CampaignBriefInput) -> str:
        parts = [
            campaign.brand_name or "",
            campaign.product or "",
            campaign.category or "",
            campaign.target_audience or "",
            campaign.brief or "",
            " ".join(campaign.required_topics),
        ]
        return " ".join(p.strip() for p in parts if p and p.strip())

    @staticmethod
    def _combine_assessments(
        creator_id: str,
        metric_out: MetricAnalysisOutput,
        content_out: ContentAnalysisOutput,
    ) -> tuple[str, str]:
        m_status = metric_out.status
        c_rel = content_out.relevance
        has_concerns = len(content_out.suitability_concerns) > 0

        if m_status == "insufficient_data" or c_rel == "insufficient_data":
            return (
                "insufficient_data",
                f"Audit for '{creator_id}' is inconclusive due to insufficient metric history "
                f"(status={m_status}) or missing content/brief text (relevance={c_rel}).",
            )

        if c_rel == "low":
            return (
                "low_fit",
                f"Creator '{creator_id}' has low content-brand relevance (similarity={content_out.similarity_score}); "
                f"metric trust status is '{m_status}'.",
            )

        if m_status == "review" or has_concerns or c_rel == "moderate":
            return (
                "needs_review",
                f"Creator '{creator_id}' requires human review: metric_status='{m_status}' "
                f"({len(metric_out.anomalies)} flagged finding(s)), content_relevance='{c_rel}', "
                f"suitability_concerns={len(content_out.suitability_concerns)}.",
            )

        return (
            "recommended",
            f"Creator '{creator_id}' shows normal historical metric consistency and high content-brand "
            f"relevance (similarity={content_out.similarity_score}). Human verification of audience "
            "demographics and brand tone is still advised.",
        )


def audit_creator(
    creator_id: str,
    posts: pd.DataFrame | list[dict[str, Any]],
    campaign: dict[str, Any] | CampaignBriefInput,
) -> AuditResponse:
    """Convenience function for programmatic integration by other specialist agents."""
    if isinstance(posts, pd.DataFrame):
        post_dicts = posts.to_dict(orient="records")
    else:
        post_dicts = posts

    brief_obj = campaign if isinstance(campaign, CampaignBriefInput) else CampaignBriefInput(**campaign)
    req = AuditRequest(creator_id=creator_id, posts=post_dicts, campaign=brief_obj)
    return CampaignAuditor().audit(req)
