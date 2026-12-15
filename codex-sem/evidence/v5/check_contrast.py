"""Rebuild SEM-05 grayscale controls from JPEGs with an independent numerical path."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import math
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "results/manifest.csv"
SPLITS = HERE.parent / "v2/results/splits.csv"
HASHES = {
    MANIFEST: "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    SPLITS: "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    HERE / "contrast.py": "bc6970a2218797d790e393916ac574245f39663b9268840355b54f166370b6e7",
}
PIXEL_HASH = "5992f1c6b644574cc83a97bd62b1c611e69b5b723023b21183c64676371cf0fb"
COLS = "white dark thick3 local3 thick9 local9 thick27 local27 thick local".split()
TOL = 1e-12


def require(condition, note):
    if not condition:
        raise ValueError(note)


def load_records(file):
    with file.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream, strict=True))


def image_from_source(folder, metadata):
    path = folder / metadata["path"]
    require(sha256(path.read_bytes()).hexdigest() == metadata["sha256"], f"JPEG mismatch {path}")
    with Image.open(path) as im:
        # Array slicing avoids calling the encoder's PIL crop routine.
        crop = np.asarray(im.convert("L"))[32:544, :1023]
        require(crop.shape == (512, 1023), f"Short source raster {path}")
        return np.asarray(Image.fromarray(crop).resize((384, 192), Image.Resampling.LANCZOS))


def separable(a, length, reduction, edge):
    # For extrema a clipped square is equivalent to replicating edge pixels.
    for _ in range(2):
        a = np.ascontiguousarray(a.T)
        if edge:
            radius = length // 2
            rows = np.arange(-radius, a.shape[0] + radius)
            a = a[rows.clip(0, a.shape[0] - 1)]
        a = reduction(sliding_window_view(a, length, axis=0), axis=-1)
    return a


def averaged(x, w):
    return separable(x.astype(np.int64), w, np.sum, False) / (w * w)


def closing(y, size):
    dilation = separable(y, size, np.max, True)
    return separable(dilation, size, np.min, True)


def q95(x):
    # Empirical linear quantile via the 256 gray levels and two order statistics.
    counts = np.bincount(x.ravel(), minlength=256).cumsum()
    position = .95 * (x.size - 1)
    k = int(position)
    lo, hi = counts.searchsorted([k, math.ceil(position)], side="right")
    return float(lo + (position - k) * (hi - lo))


def independent(x):
    high = q95(x)
    scale = max(1., high)
    out = {"white": high, "dark": np.count_nonzero(2 * x.astype(int) < high) / x.size}
    for w in (3, 9, 27):
        y = averaged(x, w)
        fill = closing(y, 5 * w)
        require(y.shape == fill.shape == (x.shape[0] - w + 1, x.shape[1] - w + 1),
                f"Unexpected raster shape at width {w}")
        require(np.all(fill >= y), f"Closing reduced a pixel at width {w}")
        out[f"thick{w}"] = float(np.square(np.clip(scale - y, 0., None)).mean() / scale**2)
        out[f"local{w}"] = float(np.square(fill - y).mean() / scale**2)
    for key in ("local", "thick"):
        out[key] = math.fsum(out[f"{key}{w}"] for w in (3, 9, 27)) / 3
    return out


def compare(actual, expected):
    require(len(actual) == len(expected), "Row count")
    errors = dict.fromkeys(COLS, 0.)
    for r, (i, reference) in zip(actual, expected.items(), strict=True):
        require(list(r) == ["id", *COLS] and r["id"] == str(i), f"Schema or ID at {i}")
        for key in COLS:
            value = float(r[key])
            delta = abs(value - reference[key])
            require(math.isfinite(value) and delta <= TOL, f"Row {i} {key} differs by {delta}")
            errors[key] = max(errors[key], delta)
    return errors


def self_test():
    for gray in (0, 1, 120, 255):
        row = independent(np.full((28, 35), gray, dtype=np.uint8))
        require(row["white"] == gray and row["dark"] == 0, "Flat level")
        for suffix in ("", "3", "9", "27"):
            require(row["local"+suffix] == 0 and row["thick"+suffix] == int(gray == 0),
                    "Flat contrast")
    tie = np.full((27, 31), 120, dtype=np.uint8)
    tie[0,:3] = [59, 60, 61]
    require(independent(tie)["dark"] == 1/tie.size, "Strict half-level tie")
    require(abs(q95(np.arange(100)) - 94.05) < TOL, "Interpolated quantile")
    x = np.random.default_rng(45).integers(0, 256, (33, 39), dtype=np.uint8)
    x[0, 0], x[-1, -1], x[0, -1], x[-1, 0] = 0, 0, 255, 255
    for w in (3, 9, 27):
        ref = np.array([[x[i:i+w, j:j+w].mean() for j in range(x.shape[1]-w+1)]
                        for i in range(x.shape[0]-w+1)])
        np.testing.assert_array_equal(averaged(x, w), ref)
        radius = (5*w)//2
        direct = ref.copy()
        for reduce in (np.max, np.min):
            old = direct.copy()
            for i, j in np.ndindex(ref.shape):
                direct[i,j] = reduce(old[max(0,i-radius):i+radius+1, max(0,j-radius):j+radius+1])
        np.testing.assert_array_equal(closing(ref, 5*w), direct)
    ref = independent(x)
    valid = {"id": "4", **{k: str(ref[k]) for k in COLS}}
    compare([valid], {4: ref})
    bad = [[], [valid]*2, [{**valid, "id": "5"}], [{**valid, "dark": "nan"}],
           [{**valid, "white": "inf"}], [{**valid, "unknown": "1"}]]
    bad.extend([[{**valid, k: str(ref[k]+1e-6)}] for k in COLS])
    for case in bad:
        try:
            compare(case, {4: ref})
        except ValueError:
            continue
        raise AssertionError("Corruption not detected")
    print("Constant, tie, quantile, direct 2D edge tests passed. Rejected", len(bad), "invalid cases.")


def audit(cache, file, root):
    for path, digest in HASHES.items():
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Changed source {path}")
    manifest = load_records(MANIFEST)
    dated = {r["path"]: r["label"] for r in load_records(SPLITS) if r["scheme"] == "date"}
    require(len(manifest) == 472 and Counter(dated.values()) == {"films": 231, "porous": 121},
            "Historical inventory")
    with np.load(cache, allow_pickle=False) as archive:
        x = archive["detail"]
    require(x.dtype == np.uint8 and x.shape == (472, 192, 384)
            and sha256(x.tobytes()).hexdigest() == PIXEL_HASH, "Cache mismatch")
    expected = {}
    for i, row in enumerate(manifest):
        raster = image_from_source(root, row)
        require(np.array_equal(raster, x[i]), f"JPEG raster mismatch at row {i}")
        if row["path"] in dated:
            require(row["label"] == dated[row["path"]], f"Label mismatch {i}")
            expected[i] = independent(raster)
    require(len(expected) == 352, "Missing dated record")
    err = compare(load_records(file), expected)
    white = [r["white"] for r in expected.values()]
    print("JPEGs and raster matches", len(manifest), "dated rows", len(expected),
          "measurements", len(expected)*len(COLS))
    print("q95 range", min(white), max(white), "fractional", sum(not v.is_integer() for v in white))
    print("Maximum absolute differences", err)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("cache", "file", "root"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    self_test()
    audit(args.cache, args.file, args.root)
