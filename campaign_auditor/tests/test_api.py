"""Tests for FastAPI endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from campaign_auditor.api import app

client = TestClient(app)


def test_health_and_sample_endpoints() -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    creators = client.get("/sample-creators")
    assert creators.status_code == 200
    assert creators.json()["is_synthetic"] is True
    assert "creator_fitness_steady" in creators.json()["creators"]

    campaigns = client.get("/sample-campaigns")
    assert campaigns.status_code == 200
    assert len(campaigns.json()["campaigns"]) >= 3

    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "Swagger UI" in docs.text or "Campaign Auditor API" in docs.text

    root = client.get("/")
    assert root.status_code == 404


def test_post_audit_creator_endpoint() -> None:
    creators = client.get("/sample-creators").json()["creators"]
    campaigns = client.get("/sample-campaigns").json()["campaigns"]

    payload = {
        "creator_id": "creator_beauty_erratic",
        "posts": creators["creator_beauty_erratic"],
        "campaign": campaigns[2],  # Skincare campaign
    }
    res = client.post("/audit-creator", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["creator_id"] == "creator_beauty_erratic"
    assert body["metric_analysis"]["status"] == "review"
    assert body["overall_assessment"] == "needs_review"
