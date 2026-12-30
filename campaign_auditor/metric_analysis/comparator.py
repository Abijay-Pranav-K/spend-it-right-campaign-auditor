"""Side-by-side comparison of anomaly-detection methods."""

from __future__ import annotations

from typing import Any

from .isolation_forest import IsolationForestResult
from .lof import LOFResult
from .statistical_analysis import StatisticalAnalysisResult


def compare_anomaly_methods(
    stat_res: StatisticalAnalysisResult,
    if_res: IsolationForestResult,
    lof_res: LOFResult,
) -> dict[str, Any]:
    """Compare flagged posts and trade-offs across Statistical, Isolation Forest, and LOF."""
    stat_set = set(stat_res.flagged_post_ids)
    if_set = set(if_res.flagged_post_ids)
    lof_set = set(lof_res.flagged_post_ids)

    all_flagged = sorted(stat_set | if_set | lof_set)
    consensus_flagged = sorted(
        pid for pid in all_flagged if sum([pid in stat_set, pid in if_set, pid in lof_set]) >= 2
    )

    return {
        "statistical_flagged": sorted(stat_set),
        "isolation_forest_flagged": sorted(if_set),
        "lof_flagged": sorted(lof_set),
        "consensus_flagged_2_of_3": consensus_flagged,
        "method_statuses": {
            "statistical_baseline": stat_res.status,
            "isolation_forest": if_res.status,
            "lof": lof_res.status,
        },
        "method_comparison_notes": {
            "statistical_baseline": (
                "High interpretability (per-metric z-score & MAD); handles univariate spikes well, "
                "but misses subtle multivariate ratio combinations."
            ),
            "isolation_forest": (
                "Captures multivariate combinations without assuming normality; requires >=6 posts "
                "and depends on contamination parameter."
            ),
            "lof": (
                "Detects local density anomalies relative to nearest neighbors; sensitive to "
                "n_neighbors on small creator histories."
            ),
        },
    }
