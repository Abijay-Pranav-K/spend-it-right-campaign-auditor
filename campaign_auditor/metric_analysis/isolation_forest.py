"""Isolation Forest anomaly detection with out-of-fold (Leave-One-Out) evaluation.

Each post is scored by an Isolation Forest fitted ONLY on the remaining posts
to avoid evaluating the model on the same data used to fit it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from campaign_auditor._ml_compat import NumpyIsolationForest, standardize_fit_transform

try:
    from sklearn.ensemble import IsolationForest as _SklearnIsolationForest
    from sklearn.preprocessing import StandardScaler as _SklearnStandardScaler
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

FEATURE_COLUMNS = [
    "engagement_rate",
    "views_to_followers",
    "likes_to_views",
    "comments_to_views",
]


@dataclass
class IsolationForestResult:
    """Output from out-of-fold Isolation Forest anomaly detection."""

    status: str  # "normal", "review", "insufficient_data"
    flagged_post_ids: list[str] = field(default_factory=list)
    per_post_scores: list[dict[str, Any]] = field(default_factory=list)
    features_used: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def run_isolation_forest(
    posts_df: pd.DataFrame,
    contamination: float = 0.05,
    random_state: int = 42,
) -> IsolationForestResult:
    """Run Leave-One-Out Isolation Forest on creator post ratio features.

    Args:
        posts_df: DataFrame enriched by ``compute_creator_metrics``.
        contamination: Expected proportion of outliers for Isolation Forest threshold.
        random_state: Random seed for reproducibility.

    Returns:
        IsolationForestResult with out-of-fold anomaly scores and limitations.
    """
    limitations: list[str] = []
    available_features = [
        col for col in FEATURE_COLUMNS if col in posts_df.columns and posts_df[col].notna().sum() >= 6
    ]
    if "shares_to_views" in posts_df.columns and posts_df["shares_to_views"].notna().all():
        available_features.append("shares_to_views")

    if len(posts_df) < 6 or len(available_features) < 2:
        limitations.append(
            f"Isolation Forest requires at least 6 posts and 2 valid ratio features "
            f"(found {len(posts_df)} posts, {len(available_features)} features)."
        )
        return IsolationForestResult(
            status="insufficient_data",
            features_used=available_features,
            limitations=limitations,
        )

    # Drop rows missing any of the selected features for modeling.
    model_df = posts_df[["post_id"] + available_features].dropna().reset_index(drop=True)
    if len(model_df) < 6:
        limitations.append(
            f"After excluding posts with missing ratios, only {len(model_df)} complete posts remain (< 6)."
        )
        return IsolationForestResult(
            status="insufficient_data",
            features_used=available_features,
            limitations=limitations,
        )

    X = model_df[available_features].to_numpy(dtype=float)
    n = len(X)
    flagged_post_ids: list[str] = []
    per_post_scores: list[dict[str, Any]] = []

    # Leave-One-Out scoring: fit scaler + IsolationForest on all rows except i, then score i.
    for i in range(n):
        train_mask = np.ones(n, dtype=bool)
        train_mask[i] = False
        X_train = X[train_mask]
        X_test = X[i : i + 1]

        if _HAS_SKLEARN:
            scaler = _SklearnStandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            clf = _SklearnIsolationForest(
                n_estimators=100,
                contamination=contamination,
                random_state=random_state,
            )
        else:
            X_train_scaled, X_test_scaled = standardize_fit_transform(X_train, X_test)
            clf = NumpyIsolationForest(
                n_estimators=100,
                contamination=contamination,
                random_state=random_state,
            )
        clf.fit(X_train_scaled)
        pred = int(clf.predict(X_test_scaled)[0])  # -1 = anomaly, 1 = normal
        score = float(clf.decision_function(X_test_scaled)[0])  # lower = more anomalous

        is_flagged = pred == -1
        post_id = str(model_df.loc[i, "post_id"])
        if is_flagged:
            flagged_post_ids.append(post_id)

        per_post_scores.append(
            {
                "post_id": post_id,
                "anomaly_score": round(score, 4),
                "is_flagged": is_flagged,
            }
        )

    limitations.append(
        "Isolation Forest is unsupervised and sensitive to the contamination hyperparameter; "
        "a flagged post indicates multivariate rarity, not proof of artificial engagement."
    )
    status = "review" if flagged_post_ids else "normal"
    return IsolationForestResult(
        status=status,
        flagged_post_ids=flagged_post_ids,
        per_post_scores=per_post_scores,
        features_used=available_features,
        limitations=limitations,
    )
