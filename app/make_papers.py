"""Write papers.csv: first 10,000 rows of the CShorten/ML-ArXiv-Papers dataset on Hugging Face."""
from datasets import load_dataset

data = load_dataset("CShorten/ML-ArXiv-Papers", split="train")
data.select(range(10000)).select_columns(["title", "abstract"]).to_csv("papers.csv")
