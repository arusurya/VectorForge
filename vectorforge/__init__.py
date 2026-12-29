import numpy as np
from .base import BruteForce
from .ivf import IVF
from .hnsw import HNSW

INDEXES = {c.__name__: c for c in (BruteForce, IVF, HNSW)}

def load(path):
    with np.load(path, allow_pickle=False) as z:
        index = INDEXES[str(z["kind"])](int(z["dim"]), str(z["metric"]))
        index._restore(z)
    return index
