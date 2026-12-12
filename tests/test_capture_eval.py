import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import capture_eval as ce

FEATS = ['signal', 'fingerprint', 'noise']

def test_groups_multi_file_scenario_by_file(synthetic):
    g = ce.capture_groups(synthetic.file, synthetic.pos, scenarios=synthetic.y.astype(str))
    assert set(g) == set(synthetic.file)

def test_groups_single_file_cut_into_blocks():
    files = ['a.csv'] * 9; pos = range(9)
    g = ce.capture_groups(files, pos, scenarios=['s'] * 9, n_blocks=3)
    assert list(g) == ['a.csv#b0'] * 3 + ['a.csv#b1'] * 3 + ['a.csv#b2'] * 3

def test_kfold_no_group_overlap_and_all_classes(synthetic):
    g = ce.capture_groups(synthetic.file, synthetic.pos, scenarios=synthetic.y.astype(str))
    for tr, te in ce.GroupedPurgedKFold(4, random_state=0).split(synthetic, synthetic.y, g):
        assert not set(g[tr]) & set(g[te])
        assert set(synthetic.y.iloc[tr]) == {0, 1}

def test_purge_removes_neighbours():
    files = np.array(['a.csv'] * 30); pos = np.arange(30); y = np.zeros(30, int)
    g = ce.capture_groups(files, pos, n_blocks=3)
    for tr, te in ce.GroupedPurgedKFold(3, purge=3, random_state=0).split(None, y, g, files, pos):
        d = np.min(np.abs(pos[te][:, None] - pos[tr][None, :]), axis=1) if len(te) else np.array([99])
        assert (d >= 3).all()

def test_separation_audit_flags_artifact():
    X = pd.DataFrame({'artifact': [0] * 50 + [1] * 50, 'x': np.random.default_rng(0).normal(size=100)})
    r = ce.separation_audit(X, [0] * 50 + [1] * 50)
    assert r.loc[r.feature == 'artifact', 'flagged'].item() and not r.loc[r.feature == 'x', 'flagged'].item()

def test_canonicalise_absent_merges_spellings():
    df = pd.DataFrame({'c': ['0', '0.0', '', 'GET']})
    assert list(ce.canonicalise_absent(df).c) == ['<absent>', '<absent>', '<absent>', 'GET']

def test_identifiability_ranks_fingerprint_first(synthetic):
    g = ce.capture_groups(synthetic.file, synthetic.pos, scenarios=synthetic.y.astype(str))
    eta = ce.capture_identifiability(synthetic[FEATS], synthetic.y, g)
    assert eta.index[0] == 'fingerprint' and eta['fingerprint'] > 0.9 and eta['noise'] < 0.05

def test_row_order_dependence_detects_drift(synthetic):
    r = ce.row_order_dependence(synthetic[['signal']], synthetic.file, synthetic.pos)
    assert (r.adjacent_over_random < 0.8).all()

def test_record_split_overestimates_and_cat_drops_shortcut(synthetic):
    X, y = synthetic[FEATS], synthetic.y.to_numpy()
    g = ce.capture_groups(synthetic.file, synthetic.pos, scenarios=synthetic.y.astype(str))
    rec = [f1_score(y[b], RandomForestClassifier(50, random_state=0).fit(X.iloc[a], y[a]).predict(X.iloc[b]), average='macro')
           for a, b in StratifiedKFold(4, shuffle=True, random_state=0).split(X, y)]
    grp = [f1_score(y[b], RandomForestClassifier(50, random_state=0).fit(X.iloc[a], y[a]).predict(X.iloc[b]), average='macro')
           for a, b in ce.GroupedPurgedKFold(4, random_state=0).split(X, y, g)]
    assert np.mean(rec) > np.mean(grp) + 0.05
    cat = ce.CaptureAwareTrainer(RandomForestClassifier(50, random_state=0), k_grid=(0, 1), n_splits=4).fit(X, y, g)
    assert cat.dropped_features_ == ['fingerprint']
    assert set(cat.predict(X.head(5))) <= {0, 1}

def test_group_balanced_weights_equal_per_group():
    g = ['a'] * 10 + ['b'] * 30; y = [0] * 40
    w = ce.group_balanced_weights(g, y)
    assert np.isclose(w[:10].sum(), w[10:].sum()) and np.isclose(w.sum(), 40)

def test_cluster_bootstrap_contains_point(synthetic):
    y = synthetic.y.to_numpy(); p = y.copy(); p[::7] = 1 - p[::7]
    point, lo, hi = ce.cluster_bootstrap_ci(y, p, synthetic.file, n_boot=200)
    assert lo <= point <= hi

def test_paired_contrasts_holm():
    df = pd.DataFrame({'pool': list(range(8)) * 2, 'arm': ['a'] * 8 + ['b'] * 8, 'v': list(np.linspace(.8, .9, 8)) + list(np.linspace(.7, .8, 8))})
    r = ce.paired_contrasts(df, 'pool', 'arm', 'v', [('a', 'b')])
    assert r.wins.item() == 8 and r.p_holm.item() < 0.05
