# Technical Audit Review — Campaign Auditor

**Scope:** Line-by-line technical, mathematical, and architectural audit of `campaign_auditor/` as currently implemented.  
**Policy:** No existing code was modified during this review. All findings below distinguish **Verified Issues** (directly observed in source code) from **Recommended Enhancements** (for future strengthening upon approval).

---

## Executive Summary

The Campaign Auditor is cleanly modularized, separates Metric Trust Analysis from Content–Brand Suitability Analysis, avoids in-sample leakage in Isolation Forest and LOF via Leave-One-Out scoring, and includes transparent limitations and synthetic data provenance tracking.

However, the audit identified **2 High**, **9 Medium**, and **5 Low** severity issues across numerical edge cases, substring matching, cross-creator embedding comparability, mixed-missingness engagement rates, and downstream integration contracts for *Influencer Intel* and a *Central Decision Engine*.

---

## Module-by-Module Technical Audit

### 1. Data Ingestion & Provenance (`campaign_auditor/data/loader.py`, `synthetic_data.py`)

#### Purpose & Methods
- `loader.py` validates the 12-column schema (`REQUIRED_COLUMNS`), parses UTC timestamps (`published_at`, `collected_at`), coerces negative metrics to `NaN`, deduplicates by `(creator_id, post_id)` keeping the latest `collected_at`, and tracks `is_synthetic` / `data_provenance`.
- `synthetic_data.py` generates 51 synthetic posts across 5 creator archetypes (`creator_fitness_steady`, `creator_tech_viral`, `creator_beauty_erratic`, `creator_micro_small`, `creator_gaming_mismatch`) and 3 sample campaigns.

#### Verified Issues
1. **[Medium] Empty-string `data_provenance` bypasses fallback (`loader.py:90`)**
   - `raw_df["data_provenance"].fillna(default_provenance).astype(str)` replaces `NaN`/`None`, but an empty string `""` or whitespace `"   "` is preserved as `""` instead of `default_provenance`.
2. **[Medium] `followers == 0` not flagged (`loader.py:104-111`)**
   - Negative numbers are coerced to `NaN` with a warning, but `followers == 0` is silently accepted even though it makes `views_to_followers` undefined (`NaN`).
3. **[Low] `drop_duplicates` with mixed `None` `creator_id` (`loader.py:122`)**
   - If `prepare_posts_dataframe` is called directly (outside `AuditRequest`) with multiple rows having `creator_id=None` and the same `post_id`, pandas treats `None == None` as identical and deduplicates across different unknown creators.

#### Synthetic Data Assessment
- Synthetic data is properly tagged (`is_synthetic=True`, `data_provenance="synthetic_demonstration_v1"`).
- **Risk:** In `synthetic_data.py`, `creator_fitness_steady` (line 99) has `followers=48000` (micro tier), even though its docstring (line 29) describes it as "Mid-tier fitness creator". No accuracy claims are made from synthetic data, which is appropriate.

---

### 2. Metric Computation (`campaign_auditor/metric_analysis/metrics.py`)

#### Purpose & Methods
- Computes per-post ratios (`engagement_rate`, `views_to_followers`, `likes_to_views`, `comments_to_views`, `shares_to_views`), summary statistics (`mean`, `median`, `std` with `ddof=1`, `cv`, `iqr`), consecutive-post deltas, and creator size tiers.

#### Verified Issues
1. **[Medium] Mixed `shares` missingness distorts `engagement_rate` (`metrics.py:110-117`)**
   - `engagement_rate` is `(likes + comments + shares.fillna(0)) / views`. If a creator has `shares` populated on 10 posts and `NaN` on 2 posts, those 2 posts have an artificially lower `engagement_rate` (mixing two different formulas in the same series), which can trigger false-positive anomaly flags.
2. **[Medium] `consecutive_changes` is computed but never analyzed (`metrics.py:136-154`)**
   - `views_pct_change` and `engagement_rate_diff` are calculated and attached to the output, but `statistical_analysis.py` never checks for abrupt consecutive-post step changes (e.g., sudden 10x drop/spike between adjacent posts).
3. **[Low] `cv = 0.0` for single-post histories (`metrics.py:69-70`)**
   - When `count == 1`, `std_val = 0.0` and `cv = 0.0`. Downstream consumers could misinterpret `cv=0.0` as "zero variance / robotic consistency" rather than "undefined for n=1". It should be `None` when `count < 2`.

---

### 3. Statistical Baseline (`campaign_auditor/metric_analysis/statistical_analysis.py`)

#### Purpose & Methods
- Computes classical z-scores (`(x - mean) / std`) and robust Modified Z-scores (`0.6745 * (x - median) / MAD`, falling back to `1.253314 * mean_ad` when `MAD == 0`). Flags posts where `|mod_z| >= 3.5` or `|z| >= 2.5`.

#### Verified Issues
1. **[Medium] Direction bug when classical z-score triggers with `mod_z == 0` (`statistical_analysis.py:123-124`)**
   - `direction = "above" if mod_z > 0 else "below"` always uses `mod_z`, even when the rule triggered via `abs(cls_z) >= z_threshold` and `mod_z == 0.0`. In that case, an above-mean outlier is mislabelled `"below"`.
2. **[Medium] Hardcoded `er >= 0.03` threshold for viral classification (`statistical_analysis.py:156`)**
   - Distinguishing `high_reach_viral_candidate` from `reach_engagement_divergence` uses a fixed `er >= 0.03` (3%). Macro creators (>500k followers) or YouTube/Instagram creators often have healthy organic ERs between 1% and 2.5%, causing genuine viral posts to be mislabelled as `reach_engagement_divergence`. Comparing against the creator's own median ER or tier-adjusted baseline is more principled.
3. **[Medium] `OR` combination of classical z-score and Modified Z-score increases false positives on skewed distributions (`statistical_analysis.py:123`)**
   - Social media view counts are right-skewed. Using `|cls_z| >= 2.5` as an independent trigger flags normal right-tail variation even when robust `|mod_z| < 2.0`.
4. **[Low] Docstring claims IQR fences (`statistical_analysis.py:3`), but IQR fences are not implemented.**

---

### 4. Isolation Forest & Local Outlier Factor (`isolation_forest.py`, `lof.py`, `_ml_compat.py`)

#### Purpose & Methods
- Both modules run Leave-One-Out (LOO) out-of-fold evaluation on standardized ratio features (`engagement_rate`, `views_to_followers`, `likes_to_views`, `comments_to_views`, plus `shares_to_views` if 100% non-null) for creators with `>= 6` complete posts.
- `_ml_compat.py` provides pure-NumPy implementations (`NumpyIsolationForest`, `NumpyLOF`) when `sklearn` DLLs are blocked.

#### Verified Issues
1. **[Medium] `NumpyLOF` duplicate-row edge case (`_ml_compat.py:176-187, 199-209`)**
   - If two posts have identical scaled feature vectors (`dist == 0.0` for `j != i`), `k_dist` can become `0.0`, clamping `lrd` to `1e9` (`1 / 1e-9`) and distorting LOF ratios for nearby points. Adding a small epsilon floor or deduplicating identical feature vectors before `k_dist` prevents numerical spikes.
2. **[Medium] All-or-nothing `shares_to_views` feature inclusion (`isolation_forest.py:62`, `lof.py:47`)**
   - If 19 of 20 posts have `shares` and 1 post is missing `shares`, `shares_to_views` is dropped for all posts. Also, if `shares_to_views` is `0.0` on every post, it adds a zero-variance feature.
3. **[Low-Medium] LOO runtime scaling & small-`n` LOF (`lof.py:74`, `isolation_forest.py:94`)**
   - LOO fits `n` models (`100 * n` trees). For `n > 50` posts, switching to 10-fold out-of-fold CV keeps runtime bounded.
   - At `n = 6`, `n_neighbors = 4` out of `5` training points, so LOF's neighborhood covers 80% of the sample, reducing local-density sensitivity.

---

### 5. Content–Brand Suitability (`preprocessing.py`, `embeddings.py`, `similarity.py`, `classification.py`)

#### Purpose & Methods
- `preprocessing.py`: Strips URLs/mentions, extracts `#hashtags`, removes stopwords.
- `embeddings.py`: Uses `sentence_transformers` (`all-MiniLM-L6-v2`) if available, otherwise TF-IDF + `TruncatedSVD` (LSA).
- `similarity.py`: Computes cosine similarity between the campaign brief and both the aggregated creator text and individual posts, blending with lexical TF-IDF similarity when `tfidf_lsa` is active.
- `classification.py`: Extracts top TF-IDF/hashtag topics, checks `matched_topics` vs. `missing_topics`, scores against 7 `CATEGORY_PROTOTYPES`, and scans `CAUTION_KEYWORDS`.

#### Verified Issues
1. **[High] Cross-creator incomparability of `tfidf_lsa` similarity scores (`similarity.py:78-79`, `embeddings.py:88-123`)**
   - `embed_texts` fits a fresh TF-IDF + SVD model on `[brief, aggregated_creator, post_1..post_n]` **per creator**. Because each creator defines a different vocabulary and SVD subspace—and `aggregated_creator` duplicates every post's terms in the IDF calculation—`similarity_score` is **not strictly comparable across different creators** in a shortlist.
2. **[High] Substring false positives in `matched_topics` (`classification.py:127`)**
   - `if all(tok in creator_vocab for tok in topic_tokens) or topic in creator_text_joined:`
   - Because `topic in creator_text_joined` performs raw substring matching, short topics like `"car"` match `"cardio"`, `"ai"` matches `"daily"`/`"training"`, and `"run"` matches `"crunchy"`, producing false-positive topic matches.
3. **[Medium] Hardcoded 7-category prototype list (`classification.py:20-28, 152-157`)**
   - Any campaign outside the 7 predefined categories (e.g., `fintech`, `education`, `fashion`) can trigger false category-mismatch warnings against `predicted_category`.
4. **[Low] Unpreprocessed `CATEGORY_PROTOTYPES` (`classification.py:137-146`)**
   - `creator_text_joined` is preprocessed (stopwords removed), whereas `CATEGORY_PROTOTYPES` are passed raw (though currently they contain no stopwords).

---

### 6. Unified Audit Engine, Schemas & API (`audit_engine.py`, `schemas.py`, `explanations.py`, `api/app.py`)

#### Purpose & Methods
- `CampaignAuditor.audit()` runs Metric Trust and Content–Brand Suitability independently, generates categorized evidence items, and combines them into `overall_assessment` (`recommended`, `needs_review`, `low_fit`, `insufficient_data`).
- `api/app.py` exposes `GET /health`, `POST /audit-creator`, `GET /sample-creators`, `GET /sample-campaigns`, and `GET /`.

#### Verified Issues
1. **[Medium] `insufficient_data` masks `low_fit` content mismatches (`audit_engine.py:186-198`)**
   - If a 3-post creator (`metric_status="insufficient_data"`) is a clear content mismatch (`relevance="low"`), `_combine_assessments` returns `"insufficient_data"` instead of surfacing the low content fit.
2. **[Medium] `metric_analysis.status == "review"` conflates healthy viral spikes with ratio divergence (`audit_engine.py:59-60`)**
   - Both `high_reach_viral_candidate` (e.g., `creator_tech_viral`) and `reach_engagement_divergence` (e.g., `creator_beauty_erratic`) produce the exact same `status="review"`, forcing downstream systems to parse free-text/pattern fields to tell them apart.
3. **[High — Integration] Missing structured decision-engine contract fields (`schemas.py:50-86`)**
   - For clean integration with **Influencer Intel** and a **Central Decision Engine**, `AuditResponse` currently lacks:
     - Top-level `campaign_id`, `audit_timestamp_utc`, and `schema_version`.
     - Explicit normalized sub-scores (`metric_trust_score` or `metric_risk_level`, `data_completeness_score`) alongside categorical statuses.
     - Strongly-typed Pydantic sub-models for `MetricAnalysisOutput.metrics` (currently `dict[str, Any]`).
     - A batch endpoint (`POST /audit-creators`) for multi-creator shortlist evaluation.

---

## Prioritized Recommendations (Pending Your Approval)

| Priority | Target | Proposed Strengthening |
| --- | --- | --- |
| **P0 (High)** | `classification.py` | Replace `topic in creator_text_joined` substring check with word-boundary / token-sequence matching so `"car"` never matches `"cardio"`. |
| **P0 (High)** | `schemas.py`, `audit_engine.py` | Add `schema_version`, `campaign_id`, `audit_timestamp`, `is_synthetic`, typed `metrics` sub-schema, and normalized confidence/completeness metadata for Decision Engine integration. |
| **P1 (Medium)** | `metrics.py` | Compute `engagement_rate` consistently (e.g., `likes_comments_er` when `shares` is partially missing, plus `full_er` where available) so mixed missingness never causes false anomalies. |
| **P1 (Medium)** | `statistical_analysis.py` | Fix `direction` to use the triggering statistic (`cls_z` vs `mod_z`), replace hardcoded `er >= 0.03` with creator-median / tier-relative comparison, and add IQR fence reporting. |
| **P1 (Medium)** | `similarity.py` / `embeddings.py` | Exclude `aggregated_creator` from the IDF-fitting corpus (fit IDF/SVD on `[brief] + posts`, then transform/average `aggregated_creator`) so creator terms aren't double-counted. |
| **P1 (Medium)** | `_ml_compat.py`, `isolation_forest.py`, `lof.py` | Guard `NumpyLOF` against identical-row `k_dist == 0`, skip constant/zero-variance features before scaling, and cap LOO to 10-fold CV when `n > 50`. |
| **P2 (Low)** | `loader.py`, `audit_engine.py`, `api/app.py` | Handle empty-string `data_provenance`, warn on `followers == 0`, return `cv=None` for `n=1`, surface `low_fit` even when metric history is small, and add `POST /audit-creators` batch endpoint. |

---

*Awaiting your approval before modifying any code.*
