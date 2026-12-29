"""Semantic paper search. CSV needs 'title' and 'abstract' columns."""
import csv, sys
from sentence_transformers import SentenceTransformer
from vectorforge import HNSW

papers = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
model = SentenceTransformer("all-MiniLM-L6-v2")
index = HNSW(384, "cosine")
index.add(range(len(papers)), model.encode([p["title"] + ". " + p["abstract"] for p in papers]))
while query := input("\nSearch (blank to quit): ").strip():
    for i, score in index.search(model.encode(query), 5):
        print(f"{score:.3f}  {papers[i]['title']}")
