"""CLI: python -m vectorforge build data.npy idx.vf | search idx.vf queries.npy"""
import argparse
import numpy as np
from . import INDEXES, load

p = argparse.ArgumentParser(prog="vectorforge")
sub = p.add_subparsers(dest="cmd", required=True)
b = sub.add_parser("build")
b.add_argument("data"); b.add_argument("out")
b.add_argument("--index", choices=INDEXES, default="HNSW")
b.add_argument("--metric", choices=["l2", "cosine", "dot"], default="l2")
s = sub.add_parser("search")
s.add_argument("path"); s.add_argument("queries"); s.add_argument("-k", type=int, default=10)
a = p.parse_args()
if a.cmd == "build":
    X = np.load(a.data)
    index = INDEXES[a.index](X.shape[1], a.metric)
    index.add(range(len(X)), X)
    index.save(a.out)
    print(f"saved {len(X)} vectors to {a.out}")
else:
    index = load(a.path)
    for q in np.atleast_2d(np.load(a.queries)):
        print(index.search(q, a.k))
