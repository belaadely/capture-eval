"""Capture-aware grouping and cross-validation."""
from __future__ import annotations
import numpy as np
import pandas as pd


def capture_groups(files, positions, scenarios=None, n_blocks: int = 3, block_rows: int | None = None) -> np.ndarray:
    """Group id for every record so that dependent records stay together.

    files      : capture file of each record (e.g. ``TCP_IP-DDoS-ICMP3_train.pcap.csv`` or a device name)
    positions  : row position of each record inside its file (temporal order proxy)
    scenarios  : optional scenario of each record. A scenario recorded in several files is grouped by file; a scenario
                 recorded in a single file is cut into ``n_blocks`` contiguous blocks (or blocks of ``block_rows`` rows),
                 so that the scenario can appear in both training and assessment without sharing neighbouring records.
                 Without scenarios every file is cut into blocks.
    """
    files = pd.Series(np.asarray(files, dtype=str)); pos = pd.Series(np.asarray(positions))
    scen = pd.Series(np.asarray(scenarios, dtype=str)) if scenarios is not None else files
    n_files = files.groupby(scen).transform('nunique')
    single = n_files == 1 if scenarios is not None else pd.Series(True, index=files.index)
    g = files.copy()
    if single.any():
        sub_pos = pos[single]; sub_files = files[single]
        if block_rows is None:
            rank0 = sub_pos.groupby(sub_files).rank(method='first') - 1          # 0 .. n-1
            n = sub_pos.groupby(sub_files).transform('size')
            b = np.minimum((rank0 * n_blocks // n).astype(int), n_blocks - 1)
        else:
            b = (sub_pos // block_rows).astype(int)
        g[single] = sub_files + '#b' + b.astype(str)
    return g.to_numpy()


class GroupedPurgedKFold:
    """K-fold over capture groups, stratified by class, with an optional purge.

    Groups of each class are dealt to folds largest-first so that every class appears in every training part.
    ``purge`` removes assessment records that lie within ``purge`` row positions of a training record of the same file
    (only relevant when one file was cut into contiguous blocks).
    """

    def __init__(self, n_splits: int = 3, purge: int = 0, random_state: int | None = None):
        self.n_splits, self.purge, self.random_state = n_splits, purge, random_state

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y, groups, files=None, positions=None):
        y = np.asarray(y); groups = np.asarray(groups, dtype=str)
        rng = np.random.default_rng(self.random_state); fold_of = {}
        for cls in np.unique(y):
            sizes = pd.Series(groups[y == cls]).value_counts()
            order = sizes.index.to_numpy(); rng.shuffle(order)
            order = sorted(order, key=lambda g: -sizes[g])
            load = np.zeros(self.n_splits)
            for g in order:
                if g in fold_of: continue
                f = int(np.argmin(load)); fold_of[g] = f; load[f] += sizes[g]
        f = np.array([fold_of[g] for g in groups])
        for k in range(self.n_splits):
            te = np.where(f == k)[0]; tr = np.where(f != k)[0]
            if self.purge and files is not None and positions is not None:
                files_ = np.asarray(files, dtype=str); pos = np.asarray(positions)
                keep = np.ones(len(te), bool)
                for file in np.unique(files_[te]):
                    tp = np.sort(pos[tr][files_[tr] == file])
                    if len(tp) == 0: continue
                    sel = np.where(files_[te] == file)[0]; p = pos[te][sel]
                    j = np.searchsorted(tp, p)
                    d = np.minimum(np.abs(p - tp[np.clip(j - 1, 0, len(tp) - 1)]), np.abs(tp[np.clip(j, 0, len(tp) - 1)] - p))
                    keep[sel[d < self.purge]] = False
                te = te[keep]
            yield tr, te
