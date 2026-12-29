"""Vector storage, brute-force search, deletion and persistence."""
import numpy as np
from .metrics import dist_many

METRICS = ("l2", "cosine", "dot")

class BruteForce:
    def __init__(self, dim, metric="l2"):
        if dim < 1 or metric not in METRICS:
            raise ValueError("bad dim or metric")
        self.dim, self.metric = dim, metric
        self.code = 0 if metric == "l2" else 1
        self.X = np.empty((0, dim), np.float32)
        self.ids = []
        self.alive = np.empty(0, bool)
        self._pos = {}

    def _prep(self, V):
        V = np.array(V, np.float32, ndmin=2, order="C")
        if V.ndim != 2 or V.shape[1] != self.dim or not np.isfinite(V).all():
            raise ValueError(f"expected finite vectors of dim {self.dim}")
        if self.metric == "cosine":
            norm = np.sqrt((V * V).sum(1, keepdims=True))
            V /= np.where(norm == 0, 1, norm)
        return V

    def add(self, ids, vectors):
        V, ids = self._prep(vectors), list(ids)
        if len(ids) != len(V) or len(set(ids)) != len(ids) or any(i in self._pos for i in ids):
            raise ValueError("ids must be unique and match the vectors")
        if not ids:
            return
        start = len(self.ids)
        self.X = np.vstack([self.X, V])
        self.ids += ids
        self.alive = np.append(self.alive, np.ones(len(ids), bool))
        self._pos.update({x: start + j for j, x in enumerate(ids)})
        self._index(start)

    def delete(self, ids):
        """Soft delete: the row stays for graph routing but is never returned."""
        for i in ids:
            self.alive[self._pos[i]] = False

    def _index(self, start):
        pass

    def _candidates(self, q, k, **params):
        rows = np.arange(len(self.ids))
        return rows, dist_many(self.X, q, rows, self.code)

    def search(self, query, k=10, **params):
        """Return [(id, score)], best first. l2: distance; otherwise similarity."""
        if k < 1:
            raise ValueError("k must be positive")
        if not self.ids:
            return []
        q = self._prep(query)[0]
        rows, d = self._candidates(q, k, **params)
        keep = self.alive[rows]
        rows, d = rows[keep], d[keep]
        if len(d) > k:
            top = np.argpartition(d, k - 1)[:k]
            rows, d = rows[top], d[top]
        order = np.argsort(d)
        scores = np.sqrt(d[order]) if self.code == 0 else -d[order]
        return [(self.ids[r], float(s)) for r, s in zip(rows[order], scores)]

    def _state(self):
        return {}

    def save(self, path):
        with open(path, "wb") as f:
            np.savez(f, kind=type(self).__name__, dim=self.dim, metric=self.metric,
                     X=self.X, ids=np.array(self.ids), alive=self.alive, **self._state())

    def _restore(self, z):
        self.X, self.alive = z["X"], z["alive"]
        self.ids = z["ids"].tolist()
        self._pos = {x: j for j, x in enumerate(self.ids)}

    def memory_bytes(self):
        return self.X.nbytes + sum(np.asarray(v).nbytes for v in self._state().values())
