"""Similarity kernels written from scratch (Numba-compiled loops)."""
import numpy as np
from numba import njit

@njit(fastmath=True, cache=True)
def dot_product(a, b):
    s = np.float32(0)
    for i in range(a.shape[0]):
        s += a[i] * b[i]
    return s

@njit(fastmath=True, cache=True)
def squared_l2(a, b):
    s = np.float32(0)
    for i in range(a.shape[0]):
        d = a[i] - b[i]
        s += d * d
    return s

def euclidean_distance(a, b):
    return float(squared_l2(a, b)) ** 0.5

def cosine_similarity(a, b):
    n = (float(dot_product(a, a)) * float(dot_product(b, b))) ** 0.5
    return float(dot_product(a, b)) / n if n else 0.0

# Internal convention: smaller distance = better. code 0 = l2, 1 = cosine/dot
@njit(fastmath=True, cache=True)
def dist(a, b, code):
    return squared_l2(a, b) if code == 0 else -dot_product(a, b)

@njit(fastmath=True, cache=True)
def dist_many(X, q, rows, code):
    out = np.empty(rows.shape[0], np.float32)
    for j in range(rows.shape[0]):
        out[j] = dist(X[rows[j]], q, code)
    return out
