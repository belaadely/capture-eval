# capture-eval

Capture-aware evaluation and training for network intrusion detection (NIDS) datasets such as CICIoMT2024 and Edge-IIoTset.

Random record-level splits of window- or packet-feature datasets put near-copies of the same capture on both sides of the split, and some datasets even encode *which file* a record came from. Scores then measure recognition of captures, not detection of attacks. `capture-eval` gives you the pieces to measure and remove that effect.

```bash
pip install git+https://github.com/belaadely/capture-eval
```

## 30-second example

```python
import capture_eval as ce
from sklearn.ensemble import RandomForestClassifier

g = ce.capture_groups(df.file, df.pos, scenarios=df.scenario)           # 1. who belongs together
audit = ce.separation_audit(df[feats], df.label != "Benign")            # 2. columns that separate classes alone
eta = ce.capture_identifiability(df[feats], df.label, g)               # 3. columns that fingerprint captures
cv = ce.GroupedPurgedKFold(n_splits=3, purge=200, random_state=0)       # 4. honest cross-validation
for tr, te in cv.split(df, df.label, g, files=df.file, positions=df.pos):
    ...
cat = ce.CaptureAwareTrainer(RandomForestClassifier()).fit(X, y, groups=g)   # 5. capture-aware training
print(cat.dropped_features_, cat.use_weights_)
point, lo, hi = ce.cluster_bootstrap_ci(y_test, y_pred, groups_test)    # 6. intervals that respect captures
```

## What is inside

| Module | Function | Purpose |
| --- | --- | --- |
| `splits` | `capture_groups`, `GroupedPurgedKFold` | group records by capture file, cut single-file scenarios into contiguous blocks, class-stratified group folds with a purge |
| `audit` | `canonicalise_absent`, `separation_audit`, `capture_identifiability`, `row_order_dependence` | find provenance artifacts and capture fingerprints before training |
| `shortcut` | `importance_gap`, `shortcut_ranking` | permutation importance on seen vs unseen captures |
| `remedy` | `group_balanced_weights`, `CaptureAwareTrainer` | capture-aware training (feature screening and group balancing chosen on grouped folds) |
| `stats` | `cluster_bootstrap_ci`, `paired_contrasts`, `holm` | capture-cluster bootstrap and paired tests across independent replicates |

## Tests

```bash
pip install -e .[test] && pytest
```

## Citation

See `CITATION.cff`. Please also cite the article: Belaadel, Moudni and Zougagh, *Benchmarking CICIoMT2024 Intrusion Detection: Resampling Trade-offs and External Assessment*.

MIT licence.
