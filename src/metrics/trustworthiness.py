import numpy as np

def _rank_neighbors(X, k):
    # Returns indices of k nearest neighbors for each row (excluding self)
    # O(N^2) distance, keep simple for PoC
    dists = np.sum((X[:,None,:]-X[None,:,:])**2, axis=2).astype(np.float64)
    np.fill_diagonal(dists, np.inf)
    idx = np.argsort(dists, axis=1)[:, :k]
    return idx

def trustworthiness(X_high, X_low, n_neighbors=15):
    # SciKit-learn 정의와 동일: 1 - (2/ (n*k*(2n-3k-1))) * sum_i sum_{j in U_i} (r_ij - k)
    n = X_high.shape[0]
    k = n_neighbors
    # neighbor sets
    Nh = _rank_neighbors(X_high, k)  # in high-D
    Nl = _rank_neighbors(X_low,  k)  # in low-D
    # ranks in high-D
    dists = np.sum((X_high[:,None,:]-X_high[None,:,:])**2, axis=2)
    order = np.argsort(dists, axis=1)
    ranks = np.empty_like(order)
    ranks[np.arange(n)[:,None], order] = np.arange(n)[None,:]
    tw_sum = 0.0
    for i in range(n):
        set_l = set(Nl[i].tolist())
        set_h = set(Nh[i].tolist())
        Ui = set_l - set_h
        if not Ui: 
            continue
        tw_sum += np.sum(ranks[i, list(Ui)] - k)
    denom = n*k*(2*n - 3*k - 1)
    return 1.0 - (2.0/denom)*tw_sum
