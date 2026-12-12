"""Capture-aware training (CAT)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import f1_score
from sklearn.utils.validation import has_fit_parameter
from .splits import GroupedPurgedKFold
from .audit import capture_identifiability


def group_balanced_weights(groups, y) -> np.ndarray:
    """Sample weights that give every capture group the same total weight within its class (class totals unchanged)."""
    df = pd.DataFrame({'g': np.asarray(groups, dtype=str), 'y': np.asarray(y)})
    n_g = df.groupby(['y', 'g']).g.transform('size').to_numpy()
    k_y = df.groupby('y').g.transform('nunique').to_numpy()
    n_y = df.groupby('y').g.transform('size').to_numpy()
    return n_y / (k_y * n_g)


class CaptureAwareTrainer(BaseEstimator, ClassifierMixin):
    """Wraps any scikit-learn classifier. On capture-grouped inner folds of the training data it chooses
    (a) how many of the most capture-identifying features to drop and (b) whether to use group-balanced weights,
    then refits on all training data. Identifiability is computed on training data only.

    >>> cat = CaptureAwareTrainer(RandomForestClassifier()).fit(X, y, groups=g)
    >>> cat.dropped_features_, cat.use_weights_
    """

    def __init__(self, estimator, k_grid=(0, 3, 5, 10, 15), weight_options=(False, True), n_splits: int = 3, random_state: int = 0):
        self.estimator, self.k_grid, self.weight_options, self.n_splits, self.random_state = estimator, k_grid, weight_options, n_splits, random_state

    def _fit_one(self, X, y, w):
        m = clone(self.estimator)
        return m.fit(X, y, sample_weight=w) if w is not None else m.fit(X, y)

    def fit(self, X: pd.DataFrame, y, groups):
        X = pd.DataFrame(X).reset_index(drop=True); y = np.asarray(y); groups = np.asarray(groups, dtype=str)
        can_weight = has_fit_parameter(self.estimator, 'sample_weight')
        eta = capture_identifiability(X, y, groups)
        folds = list(GroupedPurgedKFold(self.n_splits, random_state=self.random_state).split(X, y, groups))
        self.scores_ = {}
        for k in self.k_grid:
            if k >= X.shape[1]: continue
            cols = [c for c in X.columns if c not in list(eta.index[:k])]
            for wt in self.weight_options:
                if wt and not can_weight: continue
                s = []
                for a, b in folds:
                    w = group_balanced_weights(groups[a], y[a]) if wt else None
                    m = self._fit_one(X.iloc[a][cols], y[a], w)
                    s.append(f1_score(y[b], m.predict(X.iloc[b][cols]), average='macro'))
                self.scores_[(k, wt)] = float(np.mean(s))
        (k, wt) = max(self.scores_, key=self.scores_.get)
        self.dropped_features_ = list(eta.index[:k]); self.use_weights_ = wt; self.capture_eta2_ = eta
        self.features_ = [c for c in X.columns if c not in self.dropped_features_]
        self.model_ = self._fit_one(X[self.features_], y, group_balanced_weights(groups, y) if wt else None)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(pd.DataFrame(X)[self.features_])

    def predict_proba(self, X):
        return self.model_.predict_proba(pd.DataFrame(X)[self.features_])
