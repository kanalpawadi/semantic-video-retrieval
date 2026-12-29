"""Check that two indexes hold exactly the same data.

python scripts/compare_index_files.py index_a index_b
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

a, b = map(Path, sys.argv[1:3])
digest = [hashlib.sha256((folder / "frames.bin").read_bytes()).hexdigest() for folder in (a, b)]
same = {"frames.bin": digest[0] == digest[1]}
with np.load(a / "frames.npz") as x, np.load(b / "frames.npz") as y:
    assert sorted(x.files) == sorted(y.files)
    for name in x.files:
        same[name] = x[name].dtype == y[name].dtype and np.array_equal(x[name], y[name])
        if not same[name] and x[name].shape == y[name].shape:
            print(name, "largest difference", np.abs(x[name].astype(float) - y[name]).max())
print(same)
sys.exit(0 if all(same.values()) else 1)
