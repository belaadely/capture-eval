"""capture-eval: capture-aware evaluation and training for network intrusion detection datasets.

Random record-level splits of window- or packet-feature datasets put near-copies of the same capture on both sides
of the split. This package provides the pieces needed to evaluate and train without that leak:

- splits:   capture_groups, GroupedPurgedKFold
- audit:    canonicalise_absent, separation_audit, capture_identifiability, row_order_dependence
- shortcut: importance_gap, shortcut_ranking
- remedy:   group_balanced_weights, CaptureAwareTrainer
- stats:    cluster_bootstrap_ci, paired_contrasts
"""
from .splits import capture_groups, GroupedPurgedKFold
from .audit import canonicalise_absent, separation_audit, capture_identifiability, row_order_dependence
from .shortcut import importance_gap, shortcut_ranking
from .remedy import group_balanced_weights, CaptureAwareTrainer
from .stats import cluster_bootstrap_ci, paired_contrasts, holm

__version__ = "0.1.0"
__all__ = ["capture_groups", "GroupedPurgedKFold", "canonicalise_absent", "separation_audit", "capture_identifiability",
           "row_order_dependence", "importance_gap", "shortcut_ranking", "group_balanced_weights", "CaptureAwareTrainer",
           "cluster_bootstrap_ci", "paired_contrasts", "holm"]
