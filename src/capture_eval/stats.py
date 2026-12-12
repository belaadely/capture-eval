"""Statistics that respect dependence between records of the same capture."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score


def cluster_bootstrap_ci(y_true, y_pred, groups, metric=None, n_boot: int = 1000, alpha: float = 0.05, random_state: int = 0):
    """Percentile CI that resamples whole capture groups within each class (records of one capture are not independent).
    Returns (point, low, high)."""
    metric = metric or (lambda a, b: f1_score(a, b, average='macro'))
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); groups = np.asarray(groups, dtype=str)
    rng = np.random.default_rng(random_state)
    strata = [[np.where((y_true == c) & (groups == g))[0] for g in np.unique(groups[y_true == c])] for c in np.unique(y_true)]
    draws = []
    for _ in range(n_boot):
        idx = np.concatenate([s[j] for s in strata for j in rng.integers(0, len(s), len(s))])
        draws.append(metric(y_true[idx], y_pred[idx]))
    return float(metric(y_true, y_pred)), float(np.percentile(draws, 100 * alpha / 2)), float(np.percentile(draws, 100 * (1 - alpha / 2)))


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, float); order = np.argsort(p); m = len(p); out = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); out[j] = min(1.0, run)
    return out


def paired_contrasts(results: pd.DataFrame, replicate: str, arm: str, value: str, contrasts) -> pd.DataFrame:
    """Wilcoxon signed-rank tests of paired differences across independent replicates (e.g. disjoint record pools),
    Holm-adjusted. ``contrasts`` is a list of (arm_a, arm_b)."""
    piv = results.pivot_table(index=replicate, columns=arm, values=value)
    rows = []
    for a, b in contrasts:
        d = (piv[a] - piv[b]).dropna().to_numpy()
        p = wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else 1.0
        rows.append({'a': a, 'b': b, 'n': len(d), 'mean_diff': float(d.mean()) if len(d) else np.nan, 'wins': int((d > 0).sum()), 'p': p})
    df = pd.DataFrame(rows); df['p_holm'] = holm(df.p) if len(df) else []
    return df
