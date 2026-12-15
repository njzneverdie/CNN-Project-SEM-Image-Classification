"""Match visibly printed date glyphs on the 472 frozen NFFA JPEGs.

This is a reviewed transcription of this corpus only. The row IDs under
EXEMPLARS refer to the zero-based row of the locked SEM-01 manifest.
Neither class nor split is an input to date matching.
"""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

MANIFEST = Path(__file__).resolve().parents[1] / "results" / "manifest.csv"
MANIFEST_SHA = "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177"
EXEMPLARS = {
    0: "2016-02-10", 1: "2016-02-03", 3: "2013-09-30", 4: "2013-02-06",
    8: "2016-05-23", 10: "2013-11-22", 18: "2013-11-21", 24: "2013-12-04",
    28: "2013-07-12", 29: "2015-10-29", 34: "2016-03-01", 48: "2013-09-24",
    50: "2016-02-08", 159: "2013-08-23", 303: "2015-07-01", 304: "2014-11-07",
    305: "2015-08-06", 316: "2014-11-12",
}


def extract(file, expected):
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected JPEG: {file}")
    with Image.open(file) as raw:
        gray = np.asarray(raw.convert("L"))
    bright = (gray[500:] > 240).mean(axis=1) > 0.62
    edges = np.flatnonzero(np.diff(np.pad(bright.astype(int), 1))) + 500
    y = next((int(a) for a, b in edges.reshape(-1, 2)
              if 600 <= a <= 710 and b - a >= 8), None)
    if y == 676:
        roi = gray[y+4:y+40, 650:905]
    elif y in (608, 644):
        roi = gray[y+4:y+29, 208:327]
    else:
        return y, None
    return y, roi < 170


def main(root, output):
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != MANIFEST_SHA:
        raise ValueError("Use the original SEM-01 manifest without reordering")
    rows = list(csv.DictReader(MANIFEST.read_text().splitlines()))
    data = [extract(root / r["path"], r["sha256"]) for r in rows]
    records = []
    for row, (y, tile) in zip(rows, data):
        date, exemplar, mismatch = "", "", ""
        if tile is not None:
            candidates = sorted((int(np.count_nonzero(data[i][1] != tile)), i)
                                for i in EXEMPLARS if data[i][1].shape == tile.shape)
            if candidates[0][0] != 0 or candidates[1][0] == 0:
                raise ValueError(f"Unrecognized or ambiguous date in {row['path']}")
            mismatch, exemplar = candidates[0]
            date = EXEMPLARS[exemplar]
        records.append(dict(path=row["path"], date=date, footer_y=y,
                            exemplar_row=exemplar, differing_pixels=mismatch))
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(Counter(r["date"] for r in records))
    print("Glyph pixel differences", Counter(r["differing_pixels"] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Raw data folder containing both JPEG folders")
    parser.add_argument("output", type=Path, help="New CSV file")
    args = parser.parse_args()
    main(args.root, args.output)
