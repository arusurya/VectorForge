"""HNSW graph (Malkov & Yashunin), stored in flat arrays for Numba."""
import heapq
import numpy as np
from numba import njit
from .base import BruteForce
from .metrics import dist

# Node i owns 2M slots at layer 0 and M at each higher layer.
@njit(cache=True)
def span(i, layer, off, cnt_off, M):
    start = off[i] if layer == 0 else off[i] + 2 * M + (layer - 1) * M
    return start, cnt_off[i] + layer

@njit(cache=True)
def search_layer(X, q, eps, ef, layer, links, cnt, off, cnt_off, M, seen, stamp, code):
    cand = [(np.float32(0), 0)]
    cand.pop()
    res = [(np.float32(0), 0)]  # max-heap through negated distance
    res.pop()
    for d, e in eps:
        seen[e] = stamp
        heapq.heappush(cand, (d, e))
        heapq.heappush(res, (-d, e))
    while len(cand) > 0:
        d, c = heapq.heappop(cand)
        if len(res) >= ef and d > -res[0][0]:
            break
        start, slot = span(c, layer, off, cnt_off, M)
        for j in range(start, start + cnt[slot]):
            n = links[j]
            if seen[n] == stamp:
                continue
            seen[n] = stamp
            dn = dist(X[n], q, code)
            if len(res) < ef or dn < -res[0][0]:
                heapq.heappush(cand, (dn, n))
                heapq.heappush(res, (-dn, n))
                if len(res) > ef:
                    heapq.heappop(res)
    out = [(-d, i) for d, i in res]
    out.sort()
    return out

@njit(cache=True)
def select(X, found, m, code):
    """Algorithm 4: prefer diverse neighbours, then refill with pruned ones."""
    chosen = [0]
    chosen.pop()
    pruned = [0]
    pruned.pop()
    for d, c in found:
        if len(chosen) >= m:
            break
        good = True
        for s in chosen:
            if dist(X[c], X[s], code) < d:
                good = False
                break
        if good:
            chosen.append(c)
        else:
            pruned.append(c)
    for c in pruned:
        if len(chosen) >= m:
            break
        chosen.append(c)
    return chosen

@njit(cache=True)
def build(X, levels, start, entry, links, cnt, off, cnt_off, M, efc, code):
    seen = np.zeros(X.shape[0], np.int64)
    stamp = 0
    for i in range(start, X.shape[0]):
        if entry < 0:
            entry = i
            continue
        q = X[i]
        top = levels[entry]
        eps = [(dist(X[entry], q, code), entry)]
        for layer in range(top, -1, -1):
            stamp += 1
            ef = efc if layer <= levels[i] else 1
            eps = search_layer(X, q, eps, ef, layer, links, cnt, off, cnt_off, M, seen, stamp, code)
            if layer > levels[i]:
                continue
            a, slot = span(i, layer, off, cnt_off, M)
            for n in select(X, eps, M, code):
                links[a + cnt[slot]] = n
                cnt[slot] += 1
                b, ns = span(n, layer, off, cnt_off, M)
                cap = 2 * M if layer == 0 else M
                if cnt[ns] < cap:
                    links[b + cnt[ns]] = i
                    cnt[ns] += 1
                else:  # full: re-select among old neighbours plus i
                    pool = [(dist(X[i], X[n], code), i)]
                    for j in range(b, b + cap):
                        pool.append((dist(X[links[j]], X[n], code), links[j]))
                    pool.sort()
                    keep = select(X, pool, cap, code)
                    for j in range(len(keep)):
                        links[b + j] = keep[j]
                    cnt[ns] = len(keep)
        if levels[i] > top:
            entry = i
    return entry

@njit(cache=True)
def query(X, q, entry, top, ef, links, cnt, off, cnt_off, M, seen, code):
    eps = [(dist(X[entry], q, code), entry)]
    for layer in range(top, -1, -1):
        eps = search_layer(X, q, eps, ef if layer == 0 else 1, layer, links, cnt,
                           off, cnt_off, M, seen, top - layer + 1, code)
    rows = np.empty(len(eps), np.int64)
    d = np.empty(len(eps), np.float32)
    for j in range(len(eps)):
        d[j], rows[j] = eps[j]
    return rows, d

class HNSW(BruteForce):
    def __init__(self, dim, metric="l2", M=16, ef_construction=200, ef_search=64, seed=0):
        super().__init__(dim, metric)
        if M < 2:
            raise ValueError("M must be at least 2")
        self.M, self.efc, self.ef, self.seed = M, ef_construction, ef_search, seed
        self.entry = -1
        self.levels, self.links, self.cnt = (np.empty(0, np.int64) for _ in range(3))
        self._offsets()

    def _offsets(self):
        self.off = np.cumsum(2 * self.M + self.levels * self.M) - (2 * self.M + self.levels * self.M)
        self.cnt_off = np.cumsum(self.levels + 1) - (self.levels + 1)

    def _index(self, start):
        rng = np.random.default_rng(self.seed + start)
        u = 1.0 - rng.random(len(self.X) - start)
        new = (-np.log(u) / np.log(self.M)).astype(np.int64)
        self.levels = np.append(self.levels, new)
        self.links = np.append(self.links, np.zeros(int((2 * self.M + new * self.M).sum()), np.int64))
        self.cnt = np.append(self.cnt, np.zeros(int((new + 1).sum()), np.int64))
        self._offsets()
        self.entry = build(self.X, self.levels, start, self.entry, self.links, self.cnt,
                           self.off, self.cnt_off, self.M, self.efc, self.code)

    def _candidates(self, q, k, ef=None):
        ef = max(ef or self.ef, k) + int((~self.alive).sum())
        return query(self.X, q, self.entry, self.levels[self.entry], ef, self.links, self.cnt,
                     self.off, self.cnt_off, self.M, np.zeros(len(self.X), np.int64), self.code)

    def _state(self):
        return dict(levels=self.levels, links=self.links, cnt=self.cnt,
                    params=[self.M, self.efc, self.ef, self.seed, self.entry])

    def _restore(self, z):
        super()._restore(z)
        self.levels, self.links, self.cnt = z["levels"], z["links"], z["cnt"]
        self.M, self.efc, self.ef, self.seed, self.entry = z["params"].tolist()
        self._offsets()
