"""Inverted file index with our own k-means++ / Lloyd clustering."""
import numpy as np
from .base import BruteForce
from .metrics import dist_many

def nearest(X, C):
    """Nearest centroid (L2) for each row, in chunks to bound memory."""
    c2 = (C * C).sum(1)
    return np.concatenate([np.argmin(c2 - 2 * X[i:i + 8192] @ C.T, axis=1)
                           for i in range(0, len(X), 8192)])

def kmeans(X, k, iters, rng):
    C = np.empty((k, X.shape[1]), np.float32)
    C[0] = X[rng.integers(len(X))]
    best = ((X - C[0]) ** 2).sum(1)
    for j in range(1, k):  # k-means++ seeding
        p = best.astype(np.float64)
        C[j] = X[rng.choice(len(X), p=p / p.sum() if p.sum() else None)]
        best = np.minimum(best, ((X - C[j]) ** 2).sum(1))
    for _ in range(iters):
        a = nearest(X, C)
        for j in range(k):
            members = X[a == j]
            C[j] = members.mean(0) if len(members) else X[rng.integers(len(X))]
    return C

class IVF(BruteForce):
    def __init__(self, dim, metric="l2", nlist=100, nprobe=8, iters=10, seed=0):
        super().__init__(dim, metric)
        self.nlist, self.nprobe, self.iters, self.seed = nlist, nprobe, iters, seed
        self.C = np.empty((0, dim), np.float32)
        self.assign = np.empty(0, np.int64)

    def _index(self, start):
        if not len(self.C):  # centroids are trained on the first batch only
            rng = np.random.default_rng(self.seed)
            k = min(self.nlist, len(self.X))
            sample = self.X[rng.choice(len(self.X), min(len(self.X), 50 * k), replace=False)]
            self.C = kmeans(sample, k, self.iters, rng)
        self.assign = np.append(self.assign, nearest(self.X[start:], self.C))
        self._lists()

    def _lists(self):
        self.order = np.argsort(self.assign, kind="stable")
        self.bounds = np.searchsorted(self.assign[self.order], np.arange(len(self.C) + 1))

    def _candidates(self, q, k, nprobe=None):
        cd = dist_many(self.C, q, np.arange(len(self.C)), self.code)
        probe = np.argsort(cd)[:nprobe or self.nprobe]
        rows = np.concatenate([self.order[self.bounds[c]:self.bounds[c + 1]] for c in probe])
        return rows, dist_many(self.X, q, rows, self.code)

    def _state(self):
        return dict(C=self.C, assign=self.assign, params=[self.nlist, self.nprobe, self.iters, self.seed])

    def _restore(self, z):
        super()._restore(z)
        self.C, self.assign = z["C"], z["assign"]
        self.nlist, self.nprobe, self.iters, self.seed = z["params"].tolist()
        if len(self.C):
            self._lists()
