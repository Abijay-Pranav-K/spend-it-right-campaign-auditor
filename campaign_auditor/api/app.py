"""FastAPI service exposing Campaign Auditor endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException

from campaign_auditor.auditor import AuditRequest, AuditResponse, CampaignAuditor
from campaign_auditor.data import generate_synthetic_dataset, get_sample_campaigns

app = FastAPI(
    title="Campaign Auditor API — Spend It Right",
    description=(
        "Backend specialist AI agent for Metric Trust Analysis and Content–Brand Suitability Analysis."
    ),
    version="0.1.0",
)

_AUDITOR = CampaignAuditor()


@app.get("/health")
def health_check() -> dict[str, str]:
    """Health check endpoint for service orchestration."""
    return {"status": "ok", "agent": "campaign_auditor", "version": "0.1.0"}


@app.post("/audit-creator", response_model=AuditResponse)
def audit_creator_endpoint(request: AuditRequest) -> AuditResponse:
    """Run independent Metric Trust and Content–Brand Suitability audits for a creator."""
    if not request.creator_id.strip():
        raise HTTPException(status_code=400, detail="creator_id must not be empty.")
    return _AUDITOR.audit(request)


@app.get("/sample-creators")
def list_sample_creators() -> dict[str, Any]:
    """Return clearly labelled synthetic demonstration creator histories for testing."""
    df = generate_synthetic_dataset()
    creators: dict[str, list[dict[str, Any]]] = {}
    for cid, group in df.groupby("creator_id"):
        # Replace NaN with None for clean JSON serialization.
        clean_group = group.where(group.notna(), None)
        creators[str(cid)] = clean_group.to_dict(orient="records")
    return {
        "is_synthetic": True,
        "notice": "Synthetic demonstration data for pipeline testing only.",
        "creators": creators,
    }


@app.get("/sample-campaigns")
def list_sample_campaigns() -> dict[str, Any]:
    """Return sample campaign briefs for testing."""
    return {"campaigns": get_sample_campaigns()}
