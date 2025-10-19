import numpy as np
from src.metrics.trustworthiness import trustworthiness

def test_trustworthiness_sanity():
    Xh = np.random.RandomState(0).randn(100, 32)
    # low-d is linear projection + noise
    W = np.random.RandomState(1).randn(32, 3)
    Xl = Xh @ W + 0.01*np.random.RandomState(2).randn(100,3)
    tw = trustworthiness(Xh, Xl, n_neighbors=5)
    assert 0.0 <= tw <= 1.0

