"""Measure the transformations on the exact unresized query field."""
from pathlib import Path
import csv
from hashlib import sha256
import sys

import numpy as np
from PIL import Image
from perturb import CONDITIONS, ROOT, query_ids, transform


def main(root, output):
    if output.exists():
        raise FileExistsError(output)
    with (ROOT/"results/manifest.csv").open() as fp:
        manifest = list(csv.DictReader(fp))
    rows = []
    for i in query_ids():
        entry = manifest[i]
        path = root/entry["path"]
        if sha256(path.read_bytes()).hexdigest()!=entry["sha256"]:
            raise ValueError(path)
        with Image.open(path) as fp:
            img = fp.convert("L").crop((0,32,1023,544))
        x = np.asarray(img)
        for condition in CONDITIONS:
            view = transform(img,condition)
            y = np.asarray(view)
            delta = y.astype(np.int16)-x
            changed = int(np.count_nonzero(delta))
            clipped = ""
            if condition in ("minus20","plus20"):
                offset = 20 if condition=="plus20" else -20
                before = x.astype(np.int16) + offset
                clipped = int(np.sum((before<0)|(before>255)))
                np.testing.assert_array_equal(y, np.clip(before,0,255))
            if condition=="identity" and changed:
                raise ValueError("Identity changed a pixel")
            digest = sha256(view.resize((384,192),Image.Resampling.LANCZOS).tobytes()).hexdigest()
            rows.append(dict(id=i,condition=condition,n=x.size,changed=changed,
                             fraction=changed/x.size,clipped=clipped,mean_absolute_change=float(np.abs(delta).mean()),
                             pixel_digest=digest))
    if len(rows)!=1449:
        raise ValueError("Incomplete inventory")
    with output.open("x",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Measured",len(rows),"fields.")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
