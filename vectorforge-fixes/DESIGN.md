# Design
`BruteForce` owns storage, ids, deletion and persistence. `IVF` and `HNSW` override only indexing and candidate generation.
Cosine vectors are normalised on insert, so cosine reduces to dot product. Lower internal distance is better.

| Index | Build | Query | Extra memory |
|---|---|---|---|
| Brute force | O(ND) | O(ND) | none |
| IVF (C lists, I iterations, S samples) | O(SCDI + NCD) | about O(CD + pND/C), p = nprobe | O(CD + N) |
| HNSW (empirical) | about O(N log N * D * efConstruction) | about O(log N * D * M) | O(NM) |

**IVF:** k-means++ and Lloyd on a sample of up to 50 points per cluster, using L2.
**HNSW:** flat integer arrays so Numba can compile traversal; heuristic neighbour selection with pruned-connection refill.

## Results
Data: first 100,000 vectors of SIFT1M (128-D, L2), 200 queries, k=10, exact neighbours recomputed for each size. Run on a MacBook Neo. Full output: `benchmarks/results.csv`, `benchmarks/tradeoff.png`.

At N=100,000:

| Index | Setting | Recall@10 | Latency (ms) | Speedup | Build (s) | Memory (MB) |
|---|---|---|---|---|---|---|
| Brute force | exact | 1.000 | 1.710 | 1.0x | 0.03 | 51.2 |
| IVF | nprobe=16 | 0.976 | 0.332 | 5.2x | 0.56 | 52.2 |
| IVF | nprobe=32 | 0.997 | 0.666 | 2.6x | 0.56 | 52.2 |
| HNSW | ef=32 | 0.967 | 0.155 | 11.1x | 18.61 | 79.3 |
| HNSW | ef=64 | 0.993 | 0.157 | 10.9x | 18.61 | 79.3 |

- **Query speed:** above 0.95 recall, HNSW is about 2x faster than IVF, and about 4x faster above 0.99.
- **Cost:** HNSW takes over 30x longer to build and uses about 50% more memory.
- **Scale:** at N=1,000, HNSW with ef of 64 or more is slower than brute force, so an index is not worthwhile there.
- **Default:** ef=64 is used, as it gave higher recall than ef=32 at almost the same measured latency.
- **Timing noise:** latencies vary between runs, so small differences should not be read as meaningful.

Smaller sizes:

| N | Index | Setting | Recall@10 | Latency (ms) | Speedup | Build (s) | Memory (MB) |
|---|---|---|---|---|---|---|---|
| 1,000 | Brute force | exact | 1.000 | 0.030 | 1.0x | 0.00 | 0.5 |
| 1,000 | IVF | nprobe=8 | 0.990 | 0.019 | 1.6x | 0.01 | 0.5 |
| 1,000 | HNSW | ef=32 | 1.000 | 0.024 | 1.3x | 0.07 | 0.8 |
| 10,000 | Brute force | exact | 1.000 | 0.160 | 1.0x | 0.00 | 5.1 |
| 10,000 | IVF | nprobe=16 | 0.993 | 0.047 | 3.4x | 0.06 | 5.3 |
| 10,000 | HNSW | ef=32 | 0.997 | 0.033 | 4.8x | 0.99 | 7.9 |

## Limitations
- Deletes are soft: memory is not freed, IDs cannot be reused, and HNSW search slows as deletions grow.
- IVF trains centroids on the first batch only, so a tiny first batch gives very few clusters. Clustering uses L2 even for the dot metric.
- Every insert copies the arrays, so many small inserts are slow.
- Single-threaded, fully in memory, no quantization.
- Reported memory counts NumPy arrays only, not the Python ID list and dictionary.
