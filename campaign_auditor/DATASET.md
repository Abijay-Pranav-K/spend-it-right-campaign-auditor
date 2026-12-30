# Dataset & Data Handling Documentation

## Schema

Each creator post record supports the following fields:

- `creator_id`: Unique creator identifier
- `post_id`: Unique post identifier
- `published_at`: ISO-8601 UTC timestamp of publication
- `followers`: Follower count at collection/post time
- `views`, `likes`, `comments`, `shares`: Engagement metrics (nullable)
- `caption`: Post caption or description text
- `content_category`: Creator or post category label
- `platform`: Source platform (e.g., `instagram`, `tiktok`, `youtube_shorts`)
- `collected_at`: ISO-8601 UTC timestamp of data collection
- `is_synthetic`: Boolean flag strictly distinguishing synthetic data from real data
- `data_provenance`: Source identifier (e.g., `synthetic_demonstration_v1` or `file:<name>`)

## Data Quality & Provenance Rules

1. **Deduplication**: Records are deduplicated by `(creator_id, post_id)` keeping the latest `collected_at` snapshot.
2. **Missing & Invalid Values**: Negative metric values are coerced to `NaN` with a warning; missing `shares` are excluded from `shares_to_views` and documented in `limitations`.
3. **Synthetic Data Disclaimer**: `campaign_auditor/data/synthetic_data.py` generates clearly labelled synthetic demonstration data (`is_synthetic=True`) solely to test the software pipeline. It must **never** be used to claim real-world fraud-detection accuracy.
4. **Platform Access**: The module does not scrape or assume unrestricted social platform API access; callers provide legally permitted exported or authorized post records.
