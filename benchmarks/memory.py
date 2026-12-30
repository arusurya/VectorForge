"""HNSW memory vs recall for several M: python -m benchmarks.memory --data x.npy"""
import argparse, csv, time
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from vectorforge import BruteForce, HNSW

p = argparse.ArgumentParser(); p.add_argument("--data", required=True); a = p.parse_args()
data = np.load(a.data).astype(np.float32)
base, Q = data[:-200], data[-200:]

def search(index, **kw):
    t = time.perf_counter()
    res = [{i for i, _ in index.search(q, 10, **kw)} for q in Q]
    return res, (time.perf_counter() - t) / len(Q) * 1000

warm = HNSW(base.shape[1]); warm.add(range(100), base[:100]); search(warm)
exact = BruteForce(base.shape[1]); exact.add(range(len(base)), base)
truth, _ = search(exact)
rows = []
for M in (4, 8, 16, 32):
    index = HNSW(base.shape[1], M=M)
    t = time.perf_counter(); index.add(range(len(base)), base); built = time.perf_counter() - t
    res, ms = search(index, ef=64)
    total = index.memory_bytes()
    rows.append(dict(M=M, recall=round(sum(len(x & y) for x, y in zip(res, truth)) / (10 * len(Q)), 4),
                     latency_ms=round(ms, 3), build_s=round(built, 2), memory_mb=round(total / 1e6, 1),
                     graph_mb=round((total - index.X.nbytes) / 1e6, 1)))
    print(rows[-1], flush=True)
with open("benchmarks/memory.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
plt.plot([r["memory_mb"] for r in rows], [r["recall"] for r in rows], "o-")
for r in rows:
    plt.annotate(f"M={r['M']}", (r["memory_mb"], r["recall"]))
plt.xlabel("Memory (MB)"); plt.ylabel("Recall@10 (ef=64)"); plt.title(f"HNSW, N={len(base)}")
plt.tight_layout(); plt.savefig("benchmarks/memory.png", dpi=150)
