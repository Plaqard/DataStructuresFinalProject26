import numpy as np

def euclidean(a, b):
    """Straight-line distance: sqrt(sum((a_i - b_i)^2))"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.sum((a-b)**2)))

def cosine_similarity(a, b):
    """(a . b) / (|a| |b|), from -1 (opposite) to 1 (same direction)"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na==0 or nb==0:
        return 0.0
    return float(a@b/(na*nb))

def euclidean_distances(X, q):
    """X has shape (N, d): one feature vector per row. q has shape (d,)"""
    X, q = np.asarray(X, float), np.asarray(q, float)
    return np.sqrt(np.sum((X-q)**2, axis=1))

def cosine_distances(X, q):
    """1 - cosine_similarity(row, q) for every row of X. Returns N values"""
    X, q = np.asarray(X, float), np.asarray(q, float)
    dots = X@q
    norms = np.linalg.norm(X, axis=1) * np.linalg.norm(q)
    sims = np.zeros(len(X))
    ok = norms>0
    sims[ok] = dots[ok] / norms[ok]
    return 1.0-sims

METRICS = {"euclidean": euclidean_distances, "cosine": cosine_distances}
