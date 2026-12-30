# Campaign Auditor Architecture

## Design Principles

1. **Strict Module Separation**: Metric Trust Analysis (`metric_analysis/`) and Content–Brand Suitability Analysis (`content_analysis/`) run independently and are only combined in `auditor/audit_engine.py`.
2. **No In-Sample Leakage**: Isolation Forest and Local Outlier Factor use Leave-One-Out (out-of-fold) fitting and scoring so no post is evaluated by a model fitted on itself.
3. **Non-Accusatory Evidence**: Statistical anomalies are contextualized (e.g., `high_reach_viral_candidate` vs. `interaction_ratio_deviation`) and paired with explicit limitations and missing-data disclosures.
4. **Pluggable Embeddings**: `TextEmbedder` uses `sentence_transformers` when available and falls back deterministically to TF-IDF + TruncatedSVD (LSA), always reporting which backend produced the similarity scores.
5. **Headless Backend Integration**: The Campaign Auditor runs as an independent FastAPI microservice (`api/app.py`) returning structured `AuditResponse` JSON for consumption by *Influencer Intel*, the central *Decision Engine*, and a unified frontend developed separately.

## API & Integration Contract

- **Service Startup**: `python -m campaign_auditor.main --mode serve --host 127.0.0.1 --port 8000`
- **Interactive API Docs**: Swagger UI at `/docs` and OpenAPI schema at `/openapi.json`
- **Primary Audit Endpoint**: `POST /audit-creator` returns `AuditResponse` containing:
  - `creator_id` and `data_provenance` (including `contains_synthetic_data`, `all_synthetic`, `duplicates_removed`, `missing_value_counts`)
  - `metric_analysis` (`status`, `metrics`, `anomalies`, `method_comparison`, `evidence`, `limitations`)
  - `content_analysis` (`relevance`, `similarity_score`, `lexical_similarity_score`, `matched_topics`, `missing_topics`, `extracted_topics`, `predicted_category`, `suitability_concerns`, `evidence`, `limitations`)
  - `overall_assessment` (`recommended | needs_review | low_fit | insufficient_data`) and `overall_summary`

## Anomaly Detection Method Comparison

| Method | Strengths | Weaknesses / Limitations |
| --- | --- | --- |
| **Statistical Baseline (Z-score & MAD)** | Fully transparent per-metric thresholds; MAD is robust to single viral outliers. | Univariate only; misses multivariate combinations across ratios. |
| **Isolation Forest** | Captures nonlinear multivariate ratio anomalies without distributional assumptions. | Unsupervised; sensitive to `contamination` parameter; requires >=6 posts. |
| **Local Outlier Factor (LOF)** | Detects local density deviations relative to nearest neighbor posts. | Sensitive to `n_neighbors` and noisy on small creator histories (<15 posts). |
