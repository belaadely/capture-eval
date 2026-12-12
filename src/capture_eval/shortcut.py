"""Feature-level shortcut analysis."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def importance_gap(estimator, X_seen, y_seen, X_unseen, y_unseen, n_repeats: int = 5, scoring: str = 'f1_macro',
                   random_state: int = 0) -> pd.DataFrame:
    """Permutation importance of a fitted estimator on records from captures seen in training and on records from
    unseen captures. A feature whose importance collapses on unseen captures is a capture shortcut candidate."""
    a = permutation_importance(estimator, X_seen, y_seen, n_repeats=n_repeats, scoring=scoring, random_state=random_state)
    b = permutation_importance(estimator, X_unseen, y_unseen, n_repeats=n_repeats, scoring=scoring, random_state=random_state)
    cols = list(X_seen.columns) if hasattr(X_seen, 'columns') else [f'x{i}' for i in range(np.asarray(X_seen).shape[1])]
    df = pd.DataFrame({'feature': cols, 'importance_seen': a.importances_mean, 'importance_unseen': b.importances_mean})
    df['gap'] = df.importance_seen - df.importance_unseen
    return df.sort_values('gap', ascending=False).reset_index(drop=True)


def shortcut_ranking(importance: pd.DataFrame, eta: pd.Series) -> pd.DataFrame:
    """Rank features by (importance on seen captures, clipped at 0) x capture identifiability."""
    df = importance.set_index('feature').join(eta.rename('capture_eta2'), how='left').fillna({'capture_eta2': 0})
    df['shortcut_score'] = df.importance_seen.clip(lower=0) * df.capture_eta2
    return df.sort_values('shortcut_score', ascending=False).reset_index()
