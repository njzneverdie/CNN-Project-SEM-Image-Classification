"""Independently reconstruct all frozen SEM-04 scores, without importing the scorer."""
import argparse
import csv
import io
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path

for var in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT.parent / "results/manifest.csv"
SPLIT = ROOT.parent / "v2/results/splits.csv"
LINKS = ROOT.parent / "v2/results/links.csv"
HASHES = {
    MANIFEST: "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    SPLIT: "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    LINKS: "ba70f2831eaa941703190c438fd62fb749e5e42559a143a5077b02da1c2592b1",
    ROOT / "PROTOCOL.md": "30e13d2a7ef6ba48ee4a1e21ee716062fc10be6f4d3a4d5dda4f8f88543d5e7c",
    ROOT / "texture.py": "60dfba7ce669969527ccc521abb3b3d41b0857c58cb3071babb8931a18a83601",
}
WEIGHTS = "9617109a16463f250180008f9818336b767bdf5164315e8cd5761a8c34caa62a"
RAW = "819ea7fc6606131411ae7e8f54ac69496d21748030795e31402222e21e936fa7"
TEXTURE = "33755a14dbf8733b15511d1f0a3415f085f1082cd00fc762fb0037fe21f1b7c8"
KEY = "offset film porous cal role id".split()
SCORES = "raw5 texture5 relative prototype raw_ridge texture_ridge ratio".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, strict=True))


def inputs(cache):
    for path, expected in HASHES.items():
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Source changed: {path}")
    with np.load(cache, allow_pickle=False) as data:
        require(str(data["extractor"]) == HASHES[ROOT / "texture.py"]
                and str(data["weights"]) == WEIGHTS, "Wrong cache metadata")
        raw, texture = data["raw"], data["texture"]
    for array, cols, digest in [(raw, 768, RAW), (texture, 6208, TEXTURE)]:
        require(array.shape == (472, cols) and array.dtype == np.float32, "Feature format")
        require(sha256(array.tobytes()).hexdigest() == digest, f"Feature hash mismatch ({cols})")
        np.testing.assert_allclose(np.linalg.norm(array, axis=1), 1, rtol=0, atol=1e-6)
    blocks = np.split(texture, [288, 576, 1344, 2112, 4160], axis=1)
    for block in blocks:
        np.testing.assert_allclose(np.linalg.norm(block, axis=1), 1/np.sqrt(6), rtol=0, atol=1e-6)
    np.testing.assert_allclose(blocks[2] * np.sqrt(6), raw, rtol=0, atol=1e-6)
    return raw.astype(float), texture.astype(float)


def schedule():
    inventory = read(MANIFEST)
    index = {r["path"]: i for i, r in enumerate(inventory)}
    rows = [r for r in read(SPLIT) if r["scheme"] == "date"]
    meta = {index[r["path"]]: r for r in rows}
    require(len(inventory) == len(index) == 472 and len(rows) == len(meta) == 352, "Cohort")
    require(all(inventory[i]["label"] == r["label"] for i, r in meta.items()), "Label")
    links = [(int(r["i"]), int(r["j"])) for r in read(LINKS)]
    eligible = [(i, j) for i, j in links if i in meta and j in meta]
    require(len(links) == 7 and len(eligible) == 4, "Field link coverage")
    folds = range(4)
    films, porous = [
        [{i for i, r in meta.items() if r["label"] == label and int(r["fold"]) == f}
         for f in folds] for label in ("films", "porous")]
    require(list(map(len, films)) == [56, 60, 58, 57]
            and list(map(len, porous)) == [9, 21, 41, 50], "Date fold composition")
    all_films, all_porous = set.union(*films), set.union(*porous)
    plans = {}
    for f in folds:
        for p in folds:
            for c in folds:
                if f == c:
                    continue
                roles = {
                    "film_bank": all_films - films[f] - films[c],
                    "porous_bank": all_porous - porous[p],
                    "cal": films[c],
                    "test": films[f] | porous[p],
                }
                assignment = {i: tag for tag, ids in roles.items() for i in ids}
                require(assignment.keys() == meta.keys() and sum(map(len, roles.values())) == 352,
                        "Incomplete or overlapping roles")
                for field in ("date", "group"):
                    owners = {}
                    for i, tag in assignment.items():
                        require(owners.setdefault(meta[i][field], tag) == tag, f"Shared {field}")
                for i, j in eligible:
                    require(assignment[i] == assignment[j], f"Split repeated field {i}, {j}")
                plans[(p-f) % 4, f, p, c] = {tag: sorted(ids) for tag, ids in roles.items()}
    return {i: v["date"] for i, v in meta.items()}, plans


def pair_distances(x, ids):
    # Compute each vector difference explicitly. The cache is read only through eligible role pairs.
    d = np.full((len(x), len(x)), np.nan)
    for a, i in enumerate(ids[:-1]):
        j = ids[a+1:]
        delta = x[j] - x[i]
        d[i, j] = d[j, i] = np.sqrt(np.einsum("ij,ij->i", delta, delta))
    return d


def ridge(x, bank, y, w, query):
    # Weighted least squares with a free intercept. KKT implies 1' a = 0, beta = X' a.
    train = x[bank]
    n = len(bank)
    lhs = np.ones((n+1, n+1))
    lhs[:n, :n] = train @ train.T + np.diag(0.001 / w)
    lhs[n, n] = 0
    solution = np.linalg.solve(lhs, np.r_[y, 0.0])
    a, b = solution[:-1], solution[-1]
    beta = train.T @ a
    residual = w * (train @ beta + b - y)
    require(abs(residual.sum()) < 1e-10
            and np.max(abs(train.T @ residual + 0.001 * beta)) < 1e-10, "Ridge stationarity")
    return x[query] @ beta + b


def expected(raw, texture, days, plans):
    dr, dt = (pair_distances(x, sorted(days)) for x in (raw, texture))
    for key, roles in plans.items():
        films, porous = roles["film_bank"], roles["porous_bank"]
        query = roles["cal"] + roles["test"]
        bank = films + porous
        y = np.repeat([-1., 1.], [len(films), len(porous)])
        w = []
        centers = []
        for ids in (films, porous):
            counts = Counter(days[i] for i in ids)
            weights = np.array([1/(counts[days[i]] * len(counts)) for i in ids])
            centers.append(weights @ texture[ids])
            w.extend(weights/2)
        raw_r, tex_r = (ridge(x, bank, y, np.array(w), query) for x in (raw, texture))
        sq = [np.sum((texture[query] - center)**2, axis=1) for center in centers]
        local = {i: sorted(dt[i, j] for j in films if days[j] != days[i])[4] for i in films}
        for pos, i in enumerate(query):
            nearest = sorted((dt[i, j], j) for j in films)[:5]
            d5 = nearest[4][0]
            scale = sorted(local[j] for _, j in nearest)[2]
            raw5 = sorted(dr[i, j] for j in films)[4]
            porous5 = sorted(dt[i, j] for j in porous)[4]
            tag = "cal" if i in roles["cal"] else "test"
            yield (*key, tag, i), np.array([raw5, d5, d5/max(scale, 1e-12),
                                          sq[0][pos]-sq[1][pos], raw_r[pos], tex_r[pos],
                                          d5/max(porous5, 1e-12)])


def check_records(stream, target, columns):
    reader = csv.reader(stream, strict=True)
    require(next(reader, None) == columns, f"Expected header {columns}")
    pending = set(target)
    maximum = np.zeros(len(SCORES))
    for row in reader:
        require(len(row) == len(columns), f"Malformed {columns[-1]} row {reader.line_num}")
        key = tuple(row[:6])
        require(key in pending, f"Duplicated or invalid {columns[-1]} row {key}")
        pending.remove(key)
        if len(columns) > 6:
            errors = np.abs(np.array(row[6:], dtype=float) - target[key])
            require(np.all(errors <= 1e-9), f"{key} {SCORES[int(errors.argmax())]} error {errors.max()}")
            maximum = np.maximum(maximum, errors)
    require(not pending, f"Missing {len(pending)} {columns[-1]} rows")
    return maximum


def self_test():
    """Reject a range of malformed rows and compare KKT with a direct primal solve."""
    def check_csv(header, rows, target):
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
        stream.seek(0)
        check_records(stream, target, header)

    n = 0
    for header, row in [
        (KEY + SCORES, "0 0 0 1 cal 3 0.5 0.5 0.5 -0.5 -0.5 -0.5 0.5".split()),
        (KEY[:4] + ["id", "label"], "0 0 0 1 4 films".split()),
    ]:
        target = {tuple(row[:6]): np.array(row[6:], dtype=float)}
        check_csv(header, [row], target)
        bad = [[], [row, row], [row[:-1]], [row + [""]]]
        bad.extend([row[:i] + ["42"] + row[i+1:]] for i in range(len(header)))
        if len(header) > 6:
            bad.extend([row[:6] + [v] + row[7:]] for v in ("0.500000002", "inf", "nan"))
        for rows in bad:
            try:
                check_csv(header, rows, target)
            except ValueError:
                n += 1
            else:
                raise RuntimeError(f"Accepted corrupt rows: {rows}")

    rng = np.random.default_rng(3954)
    x = rng.normal(size=(36, 7))
    x[:, 5] = x[:, 0]
    x[:, 6] = 2
    bank, query = list(range(27)), list(range(27, 36))
    y = rng.choice([-1., 1.], size=27)
    w = rng.random(size=27)
    w /= w.sum()
    pred = ridge(x, bank, y, w, query)
    model = np.column_stack([x, np.ones(len(x))])
    matrix = model[bank] * np.sqrt(w[:, None])
    augmented = np.vstack([matrix, np.c_[np.sqrt(.001)*np.eye(7), np.zeros(7)]])
    coef = np.linalg.lstsq(augmented, np.r_[y*np.sqrt(w), np.zeros(7)], rcond=None)[0]
    error = np.max(np.abs(pred - model[query] @ coef))
    require(error < 1e-9, "Synthetic KKT check failed")
    print(f"Rejected {n} malformed inputs. Synthetic primal vs KKT error {error:.3g}.")


def audit(cache, folder):
    days, plans = schedule()
    expected_bank = {tuple(map(str, (*key, i, label)))
                     for key, role in plans.items()
                     for tag, label in [("film_bank", "films"), ("porous_bank", "porous")]
                     for i in role[tag]}
    with (folder / "banks.csv").open(newline="") as handle:
        check_records(handle, expected_bank, KEY[:4] + ["id", "label"])
    raw, texture = inputs(cache)
    target = {tuple(map(str, key)): value for key, value in expected(raw, texture, days, plans)}
    require(len(plans) == 48 and len(target) == 6996, "Unexpected rotation count")
    with (folder / "scores.csv").open(newline="") as handle:
        errors = check_records(handle, target, KEY + SCORES)
    print(f"Verified {len(expected_bank)} bank rows, {len(target)} queries and "
          f"{len(target)*len(SCORES)} scores across {len(plans)} rotations.")
    print("Maximum absolute errors:", dict(zip(SCORES, errors)))
    print("SHA-256 inputs, feature blocks, links, roles, dates, groups and ridge stationarity passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    self_test()
    audit(args.cache, args.folder)
