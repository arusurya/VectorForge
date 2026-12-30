"""Download SIFT1M and write x.npy: 100,000 base vectors followed by 200 queries."""
import os, subprocess
import h5py
import numpy as np

URL = "http://ann-benchmarks.com/sift-128-euclidean.hdf5"  # about 500 MB

if not os.path.exists("sift.hdf5"):
    subprocess.run(["curl", "-fL", "-o", "sift.part", URL], check=True)
    os.replace("sift.part", "sift.hdf5")
with h5py.File("sift.hdf5") as f:
    np.save("x.npy", np.vstack([f["train"][:100000], f["test"][:200]]))
print("wrote x.npy")
