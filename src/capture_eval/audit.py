"""Data audits that reveal shortcuts before any model is trained."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ABSENT = frozenset({'0', '0.0', '0.00', '', 'nan', 'none', 'null', '-'})


def canonicalise_absent(df: pd.DataFrame, columns=None, absent=ABSENT, token: str = '<absent>', numeric_zero: bool = False) -> pd.DataFrame:
    """Replace every spelling of an absent value by one token, so that the spelling cannot reveal which file a record
    came from (e.g. '0' in normal captures vs '0.0' in attack captures). Read the CSV with dtype=str and
    keep_default_na=False first, otherwise pandas has already merged or lost the spellings."""
    out = df.copy()
    for c in (columns if columns is not None else out.columns):
        v = out[c].astype(str).str.strip()
        out[c] = v.where(~v.str.lower().isin(absent), '0' if numeric_zero else token)
    return out


def separation_audit(X: pd.DataFrame, y, threshold: float = 0.999) -> pd.DataFrame:
    """Univariate rank AUC of every column for a binary target (normal vs attack). Columns at or above ``threshold``
    separate the classes on their own and are almost always provenance artifacts or label leaks."""
    y = np.asarray(y).astype(int); rows = []
    for c in X.columns:
        v = pd.to_numeric(X[c], errors='coerce')
        v = v.fillna(v.median()).to_numpy()
        auc = roc_auc_score(y, v) if np.unique(v).size > 1 and np.unique(y).size == 2 else 0.5
        rows.append({'feature': c, 'separation_auc': max(auc, 1 - auc)})
    r = pd.DataFrame(rows).sort_values('separation_auc', ascending=False).reset_index(drop=True)
    r['flagged'] = r.separation_auc >= threshold
    return r


def capture_identifiability(X: pd.DataFrame, y, groups) -> pd.Series:
    """eta^2 of each feature: share of its within-class rank variance explained by the capture group.
    0 = the feature says nothing about which capture a record came from; 1 = it identifies the capture."""
    y = np.asarray(y); groups = np.asarray(groups); out = {}
    for c in X.columns:
        num = den = 0.0
        for cls in np.unique(y):
            m = y == cls
            if np.unique(groups[m]).size < 2: continue
            r = pd.Series(pd.to_numeric(X[c], errors='coerce').to_numpy()[m]).rank(pct=True).fillna(0.5)
            den += float(((r - r.mean()) ** 2).sum())
            b = pd.DataFrame({'r': r.to_numpy(), 'g': groups[m]}).groupby('g').r.agg(['mean', 'size'])
            num += float((b['size'] * (b['mean'] - r.mean()) ** 2).sum())
        out[c] = num / den if den else 0.0
    return pd.Series(out).sort_values(ascending=False)


def row_order_dependence(X: pd.DataFrame, files, positions, random_state: int = 0, min_rows: int = 200) -> pd.DataFrame:
    """Median distance between neighbouring records of a file divided by the median distance between random records
    of the same file (robust-scaled features). Values well below 1 mean that neighbouring records are near-copies,
    so a random split leaks information."""
    Z = X.apply(pd.to_numeric, errors='coerce')
    iqr = (Z.quantile(.75) - Z.quantile(.25)).replace(0, 1)
    Z = ((Z - Z.median()) / iqr).fillna(0).clip(-50, 50)
    files = np.asarray(files, dtype=str); pos = np.asarray(positions); rng = np.random.default_rng(random_state); rows = []
    for f in np.unique(files):
        idx = np.where(files == f)[0]
        if len(idx) < min_rows: continue
        idx = idx[np.argsort(pos[idx])]; z = Z.to_numpy()[idx]
        adj = np.linalg.norm(z[1:] - z[:-1], axis=1); rnd = np.linalg.norm(z[rng.permutation(len(z))] - z, axis=1)
        rows.append({'file': f, 'records': len(idx), 'adjacent_over_random': float(np.median(adj) / max(np.median(rnd), 1e-12))})
    return pd.DataFrame(rows)
