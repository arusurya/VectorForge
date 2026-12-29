"""python -m benchmarks.run [--data vectors.npy]  -> results.csv and tradeoff.png"""
import argparse, csv, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from vectorforge import BruteForce, IVF, HNSW

def synthetic(n, dim=128, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(100, dim))
    return (centres[rng.integers(100, size=n)] + rng.normal(size=(n, dim))).astype(np.float32)

def run(index, Q, **kw):
    times = []
    for _ in range(5):
        t = time.perf_counter()
        res = [{i for i, _ in index.search(q, 10, **kw)} for q in Q]
        times.append(time.perf_counter() - t)
    return res, float(np.median(times)) / len(Q) * 1000

p = argparse.ArgumentParser(); p.add_argument("--data"); a = p.parse_args()
data = np.load(a.data).astype(np.float32) if a.data else synthetic(100_200)
base, Q = data[:-200], data[-200:]
warm = HNSW(base.shape[1]); warm.add(range(100), base[:100]); warm.search(Q[0])  # compile first
rows = []
for n in (1000, 10000, 100000):
    if n > len(base): break
    truth = bf_ms = None
    for cls, kwargs, name, values in [(BruteForce, {}, None, [None]),
            (IVF, {"nlist": int(n ** 0.5)}, "nprobe", [1, 4, 8, 16, 32]),
            (HNSW, {}, "ef", [16, 32, 64, 128, 256])]:
        idx = cls(base.shape[1], **kwargs)
        t = time.perf_counter(); idx.add(range(n), base[:n]); built = time.perf_counter() - t
        for v in values:
            res, ms = run(idx, Q, **({name: v} if name else {}))
            if truth is None: truth, bf_ms = res, ms
            recall = sum(len(x & y) for x, y in zip(res, truth)) / (10 * len(Q))
            rows.append(dict(n=n, index=cls.__name__, param=v, recall=round(recall, 4),
                             latency_ms=round(ms, 3), speedup=round(bf_ms / ms, 1),
                             build_s=round(built, 2), memory_mb=round(idx.memory_bytes() / 1e6, 1)))
            print(rows[-1], flush=True)
with open("benchmarks/results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
big = max(r["n"] for r in rows)
for name in ("BruteForce", "IVF", "HNSW"):
    pts = [r for r in rows if r["n"] == big and r["index"] == name]
    plt.plot([r["recall"] for r in pts], [r["latency_ms"] for r in pts], "o-", label=name)
plt.yscale("log"); plt.xlabel("Recall@10"); plt.ylabel("Latency (ms)"); plt.title(f"N={big}")
plt.legend(); plt.savefig("benchmarks/tradeoff.png", dpi=150)
