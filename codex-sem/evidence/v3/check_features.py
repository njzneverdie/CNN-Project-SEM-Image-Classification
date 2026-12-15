"""Validate transforms and independently sample distances by direct subtraction."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return list(csv.DictReader(path.read_text().splitlines()))


def audit(cache, folder):
    with np.load(cache) as archive:
        features = {k:archive[k].astype(np.float64) for k in
                    ("raw","equalized","percentile","local_high","local_low")}
        hashes = {k:sha256(archive[k].tobytes()).hexdigest() for k in features}
    if hashes != json.loads((folder/"design.json").read_text())["features"]:
        raise ValueError("Wrong features")
    manifest = read(HERE.parent/"results/manifest.csv")
    idx = {r["path"]:i for i,r in enumerate(manifest)}
    banks = read(folder/"banks.csv")
    by_group = {}
    for r in read(folder/"components.csv"):
        key = r["method"],r["fold"],r["cal_fold"],r["role"]
        by_group.setdefault(key,[]).append(r)
    n = 0
    for (m,f,j,_),rows in by_group.items():
        ids = [idx[r["path"]] for r in banks if r["fold"]==f and r["cal_fold"]==j]
        bank = features[m][ids]
        for r in (rows[0],rows[len(rows)//2],rows[-1]):
            q = features[m][idx[r["path"]]]
            if q.ndim == 1:
                score = sorted(np.linalg.norm(bank-q,axis=-1))[4]
            else:
                score = max(np.linalg.norm(bank-tile,axis=-1).min() for tile in q)
            np.testing.assert_allclose(score,float(r["score"]),rtol=0,atol=1e-10)
            n += 1
    print("Matched all embedding hashes and",n,"sampled distances by direct subtraction.")


def transforms():
    from features import equalize, percentile
    flat = np.full((4,5),80,dtype=np.uint8)
    ramp = np.arange(256,dtype=np.uint8).reshape(16,16)
    for fn in (equalize,percentile):
        np.testing.assert_array_equal(fn(flat),flat)
        result = fn(ramp)
        if result.dtype!=np.uint8 or not np.all(np.diff(result.ravel().astype(int))>=0):
            raise ValueError("Transform must be monotonic")
    np.testing.assert_array_equal(equalize(ramp),ramp)
    np.testing.assert_array_equal(equalize(np.array([5,5,50,90,90],dtype=np.uint8)),[0,0,85,255,255])
    np.testing.assert_array_equal(percentile(np.arange(101,dtype=np.uint8))[[0,1,50,99,100]],[0,0,128,255,255])
    print("Intensity edge cases passed.")


if __name__=="__main__":
    transforms()
    audit(*map(Path,sys.argv[1:]))
