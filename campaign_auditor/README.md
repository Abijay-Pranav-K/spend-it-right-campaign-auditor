# Campaign Auditor — Spend It Right

Backend specialist AI agent for **Metric Trust Analysis** and **Content–Brand Suitability Analysis**, designed for independent execution and clean integration into the Spend It Right multi-agent creator campaign planning system (alongside *Trend Scout*, *Influencer Intel*, and the central *Decision Engine*).

## Key Capabilities

1. **Metric Trust Analysis (`metric_analysis/`)**:
   - Computes engagement rate, views-to-followers, likes-to-views, comments-to-views, shares-to-views (when available), historical mean/median/std/CV/IQR, and consecutive post performance changes.
   - Compares three anomaly-detection approaches using **out-of-fold (Leave-One-Out)** evaluation where applicable:
     - Transparent Statistical Baseline (classical z-score + robust Modified Z-score via MAD).
     - Isolation Forest (`StandardScaler` + Leave-One-Out scoring).
     - Local Outlier Factor (`novelty=True` + Leave-One-Out scoring).
   - Never automatically labels a creator as "fake" or "fraudulent"; produces evidence-based warnings, contextual explanations (e.g., viral reach vs. ratio divergence), and explicit limitations.

2. **Content–Brand Suitability Analysis (`content_analysis/`)**:
   - Preprocesses captions, removes URLs/mentions, extracts hashtags.
   - Embeds campaign brief and creator captions (uses `sentence-transformers` if installed, otherwise falls back cleanly to TF-IDF + TruncatedSVD LSA and reports the active backend).
   - Computes cosine similarity, extracts topics, identifies `matched_topics` and `missing_topics`, and checks category alignment & caution keywords.
   - Explicitly separates topical similarity from brand safety and audience demographics.

3. **Unified Audit Engine & Backend API (`auditor/`, `api/`)**:
   - `POST /audit-creator` returns structured JSON (`AuditResponse`) combining independent metric and content audits for downstream consumption by *Influencer Intel* and the central *Decision Engine*.

## Setup & Installation

From the repository root (`c:\project repo\RoadSafety`):

```powershell
python -m pip install -r campaign_auditor/requirements.txt
```

## Running Tests

```powershell
python -m pytest campaign_auditor/tests -v
```

## Running the End-to-End CLI Demo

```powershell
python -m campaign_auditor.main --mode demo
```

This generates `campaign_auditor/data/sample_creators.csv` (clearly labelled `is_synthetic=True`) and prints audit results across all 5 synthetic creator profiles.

## Running & Testing the Backend API

Start the FastAPI service independently:

```powershell
python -m campaign_auditor.main --mode serve --host 127.0.0.1 --port 8000
```

### Available Endpoints
- `GET /health` — Service health check.
- `POST /audit-creator` — Accepts `AuditRequest` (`creator_id`, `posts`, `campaign`) and returns structured `AuditResponse` JSON.
- `GET /sample-creators` — Returns clearly labelled synthetic creator post histories for testing.
- `GET /sample-campaigns` — Returns sample campaign briefs for testing.

### Testing with Swagger UI (`/docs`) or Postman
1. **Swagger UI**: Open `http://127.0.0.1:8000/docs` in your browser, expand `POST /audit-creator`, click **Try it out**, paste a creator and campaign from `/sample-creators` and `/sample-campaigns`, and click **Execute**.
2. **Postman / `curl`**:
   - Send `GET http://127.0.0.1:8000/health` to verify the service is online.
   - Send `POST http://127.0.0.1:8000/audit-creator` with `Content-Type: application/json` and an `AuditRequest` JSON body.

## Python Integration Example

```python
from campaign_auditor.auditor import audit_creator

result = audit_creator(
    creator_id="creator_fitness_steady",
    posts=posts_list_or_dataframe,
    campaign={
        "brand_name": "PurePulse Nutrition",
        "product": "Plant-Based Recovery Protein",
        "category": "fitness_wellness",
        "brief": "Looking for fitness and nutrition creators...",
        "required_topics": ["fitness", "nutrition", "protein"],
    },
)
print(result.model_dump_json(indent=2))
```
