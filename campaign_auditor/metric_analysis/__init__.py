"""Metric Trust Analysis modules: statistical baseline, Isolation Forest, and LOF."""

from .comparator import compare_anomaly_methods
from .isolation_forest import IsolationForestResult, run_isolation_forest
from .lof import LOFResult, run_lof
from .metrics import MetricComputationResult, compute_creator_metrics
from .statistical_analysis import StatisticalAnalysisResult, run_statistical_analysis

__all__ = [
    "MetricComputationResult",
    "compute_creator_metrics",
    "StatisticalAnalysisResult",
    "run_statistical_analysis",
    "IsolationForestResult",
    "run_isolation_forest",
    "LOFResult",
    "run_lof",
    "compare_anomaly_methods",
]
