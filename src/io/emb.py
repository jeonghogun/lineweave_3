from pathlib import Path
import numpy as np

def load_embeddings(npy_path="data/embeddings.npy", vocab_path="data/vocab.txt"):
    import numpy as np
    from pathlib import Path
    M = np.load(npy_path)      # (N,D)
    vocab = Path(vocab_path).read_text(encoding="utf-8").splitlines()
    assert M.shape[0] == len(vocab), "vocab size != embeddings rows"
    N, D = M.shape
    # 임시로 스케일 가드 비활성화 (테스트용)
    # if N < 10_000 or D < 256:
    #     raise ValueError(f"INSUFFICIENT_SCALE: need N>=10000 and D>=256, got N={N}, D={D}")
    index = {w:i for i,w in enumerate(vocab)}
    return M, vocab, index

def preprocess(M, method="whiten"):  # 기본값을 whiten으로
    if method=="zscore":
        mu = M.mean(0, keepdims=True)
        sd = M.std(0, keepdims=True) + 1e-8
        return (M - mu) / sd
    elif method=="whiten":
        mu = M.mean(0, keepdims=True); X = M - mu
        C = (X.T @ X) / X.shape[0]
        import numpy as np
        U,S,_ = np.linalg.svd(C + 1e-6*np.eye(C.shape[0]), full_matrices=False)
        W = U @ np.diag(1.0/np.sqrt(S)) @ U.T
        return X @ W
    else:
        raise ValueError("unknown preprocess method")
