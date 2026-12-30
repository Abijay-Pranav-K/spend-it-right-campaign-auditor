"""Local Outlier Factor (LOF) anomaly detection with out-of-fold evaluation.

Uses ``novelty=True`` in Leave-One-Out mode so each post is scored against
the density of the remaining posts rather than the dataset it was fitted on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from campaign_auditor._ml_compat import NumpyLOF, standardize_fit_transform

try:
    from sklearn.neighbors import LocalOutlierFactor as _SklearnLOF
    from sklearn.preprocessing import StandardScaler as _SklearnStandardScaler
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

from .isolation_forest import FEATURE_COLUMNS


@dataclass
class LOFResult:
    """Output from out-of-fold Local Outlier Factor anomaly detection."""

    status: str  # "normal", "review", "insufficient_data"
    flagged_post_ids: list[str] = field(default_factory=list)
    per_post_scores: list[dict[str, Any]] = field(default_factory=list)
    features_used: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


def run_lof(
    posts_df: pd.DataFrame,
    contamination: float = 0.05,
) -> LOFResult:
    """Run Leave-One-Out Local Outlier Factor (novelty=True) on creator post ratios."""
    limitations: list[str] = []
    available_features = [
        col for col in FEATURE_COLUMNS if col in posts_df.columns and posts_df[col].notna().sum() >= 6
    ]
    if "shares_to_views" in posts_df.columns and posts_df["shares_to_views"].notna().all():
        available_features.append("shares_to_views")

    if len(posts_df) < 6 or len(available_features) < 2:
        limitations.append(
            f"LOF requires at least 6 posts and 2 valid ratio features "
            f"(found {len(posts_df)} posts, {len(available_features)} features)."
        )
        return LOFResult(
            status="insufficient_data",
            features_used=available_features,
            limitations=limitations,
        )

    model_df = posts_df[["post_id"] + available_features].dropna().reset_index(drop=True)
    if len(model_df) < 6:
        limitations.append(
            f"After excluding posts with missing ratios, only {len(model_df)} complete posts remain (< 6)."
        )
        return LOFResult(
            status="insufficient_data",
            features_used=available_features,
            limitations=limitations,
        )

    X = model_df[available_features].to_numpy(dtype=float)
    n = len(X)
    n_neighbors = min(5, max(2, n - 2))
    flagged_post_ids: list[str] = []
    per_post_scores: list[dict[str, Any]] = []

    for i in range(n):
        train_mask = np.ones(n, dtype=bool)
        train_mask[i] = False
        X_train = X[train_mask]
        X_test = X[i : i + 1]

        if _HAS_SKLEARN:
            scaler = _SklearnStandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            lof = _SklearnLOF(
                n_neighbors=n_neighbors,
                novelty=True,
                contamination=contamination,
            )
        else:
            X_train_scaled, X_test_scaled = standardize_fit_transform(X_train, X_test)
            lof = NumpyLOF(
                n_neighbors=n_neighbors,
                contamination=contamination,
            )
        lof.fit(X_train_scaled)
        pred = int(lof.predict(X_test_scaled)[0])
        score = float(lof.decision_function(X_test_scaled)[0])

        is_flagged = pred == -1
        post_id = str(model_df.loc[i, "post_id"])
        if is_flagged:
            flagged_post_ids.append(post_id)

        per_post_scores.append(
            {
                "post_id": post_id,
                "lof_decision_score": round(score, 4),
                "is_flagged": is_flagged,
            }
        )

    limitations.append(
        f"LOF (n_neighbors={n_neighbors}) measures local density deviations; "
        "on small creator histories (<15 posts), neighbor distances can fluctuate."
    )
    status = "review" if flagged_post_ids else "normal"
    return LOFResult(
        status=status,
        flagged_post_ids=flagged_post_ids,
        per_post_scores=per_post_scores,
        features_used=available_features,
        limitations=limitations,
    )
