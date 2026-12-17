"""Re-encode the incomplete-size last batch under every stress condition."""
import csv
import sys
from pathlib import Path

import numpy as np

from perturb import CONDITIONS, ROOT, encode_batch, fingerprint, query_ids, verify_pixels
from zoom import digest, model


def recheck(images, cache):
    verify_pixels()
    path = ROOT / "results/manifest.csv"
    if digest(path) != "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177":
        raise ValueError("Inventory changed")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    ids = query_ids()[204:]
    if len(ids) != 3:
        raise ValueError("Expected 3 images in the last batch")
    tower = model()
    for condition in CONDITIONS:
        rebuilt = encode_batch(tower, ids, rows, images, condition)
        with np.load(cache / condition / "batch-204.npz", allow_pickle=False) as ref:
            if fingerprint(ref) != str(ref["digest"]) or fingerprint(rebuilt) != fingerprint(ref):
                raise ValueError(f"Different fingerprint for {condition}")
            for name, values in rebuilt.items():
                np.testing.assert_array_equal(ref[name], values)
        print(condition, ids.tolist(), fingerprint(rebuilt), flush=True)


if __name__ == "__main__":
    recheck(*map(Path, sys.argv[1:]))
