# VectorForge
A vector search engine from scratch: exact search, IVF and HNSW (Python, NumPy, Numba).

## Setup
    pip install -r requirements.txt
    python -m pytest -q
    python -m benchmarks.run                 # synthetic data
    python -m benchmarks.run --data x.npy    # your own vectors (last 200 rows are queries)

## Reproduce the SIFT results
    python -m benchmarks.prepare_sift        # downloads about 500 MB, writes x.npy
    python -m benchmarks.run --data x.npy
    python -m benchmarks.memory --data x.npy

## Library
```python
from vectorforge import HNSW, load
index = HNSW(dim=128, metric="cosine")   # also "l2", "dot"; or IVF, BruteForce
index.add(ids, vectors)                  # bulk and incremental
index.search(query, k=10)
index.delete([ids[0]])
index.save("idx.vf"); index = load("idx.vf")
```
## CLI
    python -m vectorforge build data.npy idx.vf --index HNSW --metric l2
    python -m vectorforge search idx.vf queries.npy -k 5
## Demo
Paper data: [CShorten/ML-ArXiv-Papers](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers).

    python -m app.make_papers                # writes papers.csv
    python -m app.search_papers papers.csv   # columns: title, abstract

Demo video: ADD LINK
