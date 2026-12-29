import numpy as np
import pytest
from vectorforge import BruteForce, IVF, HNSW, load
from vectorforge.metrics import cosine_similarity, euclidean_distance, dot_product

X = np.random.default_rng(1).normal(size=(2000, 32)).astype(np.float32)

def test_metrics():
    a, b = X[0], X[1]
    assert dot_product(a, b) == pytest.approx(float(a @ b), rel=1e-4)
    assert euclidean_distance(a, b) == pytest.approx(np.linalg.norm(a - b), rel=1e-4)
    assert cosine_similarity(a, a) == pytest.approx(1, rel=1e-4)

@pytest.mark.parametrize("metric", ["l2", "cosine", "dot"])
def test_brute_matches_numpy(metric):
    idx = BruteForce(32, metric); idx.add(range(len(X)), X)
    q, n = X[5] + 0.1, np.linalg.norm(X, axis=1)
    score = {"l2": -np.linalg.norm(X - q, axis=1), "dot": X @ q, "cosine": X @ q / n}[metric]
    assert [i for i, _ in idx.search(q, 10)] == np.argsort(-score)[:10].tolist()

@pytest.mark.parametrize("cls", [IVF, HNSW])
def test_recall_persist_insert_delete(cls, tmp_path):
    exact, idx = BruteForce(32), cls(32)
    for index in (exact, idx):
        index.add(range(1500), X[:1500])
        index.add(range(1500, 2000), X[1500:])
    kw = {"nprobe": 40} if cls is IVF else {"ef": 200}
    hits = sum(len({i for i, _ in exact.search(q)} & {i for i, _ in idx.search(q, **kw)}) for q in X[:50])
    assert hits / 500 >= 0.9
    idx.delete([7])
    assert 7 not in [i for i, _ in idx.search(X[7])]
    idx.save(tmp_path / "i")
    assert load(tmp_path / "i").search(X[3]) == idx.search(X[3])

def test_bad_input():
    idx = HNSW(32)
    assert idx.search(X[0]) == []
    idx.add([1], X[:1])
    with pytest.raises(ValueError):
        idx.add([1], X[:1])
    with pytest.raises(ValueError):
        idx.search(np.zeros(3))
