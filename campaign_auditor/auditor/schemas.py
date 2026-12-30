"""Pydantic schemas for Campaign Auditor inputs and unified structured outputs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PostInput(BaseModel):
    """Single historical creator post record."""

    creator_id: str | None = None
    post_id: str
    published_at: str | None = None
    followers: float | None = None
    views: float | None = None
    likes: float | None = None
    comments: float | None = None
    shares: float | None = None
    caption: str = ""
    content_category: str | None = None
    platform: str | None = None
    collected_at: str | None = None
    is_synthetic: bool = False
    data_provenance: str | None = None


class CampaignBriefInput(BaseModel):
    """Campaign brief and brand requirements."""

    campaign_id: str | None = None
    brand_name: str | None = None
    product: str | None = None
    category: str | None = None
    target_audience: str | None = None
    brief: str = ""
    required_topics: list[str] = Field(default_factory=list)
    brand_safety_notes: str | None = None


class AuditRequest(BaseModel):
    """Request payload for POST /audit-creator."""

    creator_id: str
    posts: list[PostInput] = Field(default_factory=list)
    campaign: CampaignBriefInput


class MetricAnalysisOutput(BaseModel):
    """Structured output of the Metric Trust Analysis module."""

    status: Literal["normal", "review", "insufficient_data"]
    metrics: dict[str, Any]
    anomalies: list[dict[str, Any]]
    method_comparison: dict[str, Any]
    evidence: list[dict[str, Any]]
    limitations: list[str]


class ContentAnalysisOutput(BaseModel):
    """Structured output of the Content-Brand Suitability module."""

    relevance: Literal["high", "moderate", "low", "insufficient_data"]
    similarity_score: float
    lexical_similarity_score: float
    matched_topics: list[str]
    missing_topics: list[str]
    extracted_topics: list[str]
    predicted_category: str
    suitability_concerns: list[str]
    evidence: list[dict[str, Any]]
    limitations: list[str]


class AuditResponse(BaseModel):
    """Unified Campaign Auditor response."""

    creator_id: str
    data_provenance: dict[str, Any]
    metric_analysis: MetricAnalysisOutput
    content_analysis: ContentAnalysisOutput
    overall_assessment: Literal[
        "recommended", "needs_review", "low_fit", "insufficient_data"
    ]
    overall_summary: str
