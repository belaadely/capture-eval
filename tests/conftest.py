import numpy as np, pandas as pd, pytest

@pytest.fixture
def synthetic():
    """Two classes, 4 captures per class. Feature 'fingerprint' identifies the capture (a shortcut);
    'signal' carries the real class difference; rows drift within a capture so neighbours are near-copies."""
    rng = np.random.default_rng(0); rows = []
    for cls in [0, 1]:
        for cap in range(4):
            n = 400; drift = np.cumsum(rng.normal(0, .3, n))
            fp = rng.normal(20 * cap + 10 * cls, .3, n)          # identifies the capture; class only within seen captures
            rows.append(pd.DataFrame({'signal': rng.normal(.6 * cls, .1, n) + drift, 'fingerprint': fp,
                                      'noise': rng.normal(0, 1, n), 'y': cls, 'file': f'c{cls}_{cap}.csv', 'pos': np.arange(n)}))
    return pd.concat(rows, ignore_index=True)
