"""Audit exported SEM splits and predictions independently, with no ML packages."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

FOLDERS = {"Films_Coated_Surface": "films", "Porous_Sponge": "porous"}
# SHA-256 over sorted, unique "label file_digest\n" pairs from the local raw release.
COHORT = "3732ad70c22f8ade2079e91db1f8b9836cf7c366d2753713b90bd201ef8fc49f"
METHODS = ("baseline", "ae")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        names = rows.fieldnames or []
        require(len(names) == len(set(names)) and set(fields.split()) <= set(names),
                f"{path.name}: missing or duplicate columns")
        for row in rows:
            require(None not in row and all(row[k] for k in fields.split()),
                    f"{path.name}: malformed row {rows.line_num}")
            yield row


def check_manifest(path):
    rows = list(read_csv(path, "path sha256 pixel_sha256 split label"))
    for key in ("path", "sha256", "pixel_sha256"):
        require(len({r[key] for r in rows}) == len(rows), f"repeated {key}")
    for row in rows:
        for key in ("sha256", "pixel_sha256"):
            require(re.fullmatch("[a-f0-9]{64}", row[key]), f"invalid {key}")
    cohort = sorted((r["label"], r["sha256"]) for r in rows)
    encoded = "".join(f"{label} {digest}\n" for label, digest in cohort).encode()
    require(hashlib.sha256(encoded).hexdigest() == COHORT, "unexpected cohort or labels")
    ordered = sorted(rows, key=lambda r: r["sha256"])
    films = [r["split"] for r in ordered if r["label"] == "films"]
    porous = [r["split"] for r in ordered if r["label"] == "porous"]
    require(films == ["train"] * 181 + ["val"] * 61 + ["test"] * 61,
            "films do not follow the frozen SHA-256 split")
    require(porous == ["test"] * 169, "porous must appear only in test")
    return rows


def check_raw(root, rows):
    # Only files of equal length can be duplicates. Always hash the two study folders.
    sizes = defaultdict(list)
    for path in root.glob("*/*.jpg"):
        sizes[path.stat().st_size].append(path)
    hashes = defaultdict(list)
    selected = {}
    for items in sizes.values():
        for path in items:
            label = FOLDERS.get(path.parent.name)
            if len(items) == 1 and label is None:
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[digest].append(path.parent.name)
            if label:
                selected[path.relative_to(root).as_posix()] = (label, digest)
    groups = Counter(len(names) for names in hashes.values() if len(names) > 1)
    total = sum(map(len, sizes.values()))
    require(all(len(set(names)) == 1 for names in hashes.values()), "cross-label duplicate")
    require(total == 18577 and groups == {2: 213, 3: 6, 4: 3}, "unexpected raw archive inventory")
    require(len(selected) == 479 and set(selected.values()) ==
            {(r["label"], r["sha256"]) for r in rows}, "raw subset differs from manifest")
    first = {}
    for name in sorted(selected):
        first.setdefault(selected[name], name)
    for r in rows:
        require(r["path"] == first[r["label"], r["sha256"]],
                f"raw representative mismatch: {r['path']}")
    print("Raw JPEG audit passed: 18,577 files, 18,343 unique byte streams.")


def compute(scored, threshold):
    """Image AUROC via all positive-negative pairs. No rank or curve library."""
    pos = [s for label, s in scored if label == "porous"]
    neg = [s for label, s in scored if label == "films"]
    require(pos and neg, "both test classes required")
    pairs = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    tp = sum(p > threshold for p in pos)
    fp = sum(n > threshold for n in neg)
    return dict(auc=pairs / (len(pos) * len(neg)), tp=tp, fp=fp,
                fn=len(pos) - tp, tn=len(neg) - fp)


def read_predictions(path, rows, split):
    expected = {r["path"]: r["label"] for r in rows if r["split"] == split}
    predictions = list(read_csv(path, "path label baseline ae"))
    require(len(predictions) == len(expected) and
            {r["path"]: r["label"] for r in predictions} == expected,
            f"{path.name}: must match all and only {split} paths and labels exactly once")
    for row in predictions:
        for key in METHODS:
            score = float(row[key])
            require(math.isfinite(score) and score >= 0, f"{path.name}: invalid {key} score")
            row[key] = score
    return predictions


def check_lock(directory, rows):
    lock = json.loads((directory / "lock.json").read_text())
    here = Path(__file__).resolve().parent
    inputs = [here / name for name in ("run.py", "PROTOCOL.md", "requirements.txt")]
    inputs.extend([directory / "manifest.csv", directory / "duplicates.csv"])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    require(lock["input_sha256"] == hashes, "input digests differ from lock.json")
    require(lock["seed"] == 42, "unexpected seed")

    validation = read_predictions(directory / "validation.csv", rows, "val")
    thresholds = lock["thresholds"]
    # For q=.95, higher uses zero-based rank ceil((n-1) * 95 / 100).
    index = (95 * (len(validation) - 1) + 99) // 100
    for method in METHODS:
        cutoff = sorted(r[method] for r in validation)[index]
        require(type(thresholds[method]) in (int, float) and thresholds[method] == cutoff,
                f"{method}: cutoff differs from validation 95th percentile")

    history = list(read_csv(directory / "epochs.csv", "epoch train_mse val_mse"))
    require([int(r["epoch"]) for r in history] == list(range(1, 16)), "unexpected epoch sequence")
    losses = [float(r["val_mse"]) for r in history]
    require(all(math.isfinite(v) and v >= 0 for v in losses), "invalid validation MSE")
    selected = losses.index(min(losses)) + 1
    require(type(lock["epoch"]) is int and lock["epoch"] == selected,
            "expected the earliest minimum validation MSE epoch")
    mean = math.fsum(r["ae"] for r in validation) / len(validation)
    require(math.isclose(mean, min(losses), rel_tol=1e-12, abs_tol=0),
            "selected epoch MSE differs from mean validation AE score")
    return thresholds


def check_failure(path, predictions, cutoff):
    # Select by score and then by ascending path, independent of CSV order.
    misses = sorted((r["ae"], r["path"]) for r in predictions
                    if r["label"] == "porous" and r["ae"] <= cutoff)
    alarms = sorted((-r["ae"], r["path"]) for r in predictions
                    if r["label"] == "films" and r["ae"] > cutoff)
    candidates = misses or alarms
    expected = None
    if candidates:
        name = candidates[0][1]
        expected = next(r for r in predictions if r["path"] == name)
    failure = json.loads(path.read_text())
    require(failure == expected and (failure is None or
            all(type(failure[k]) in (int, float) for k in METHODS)),
            "failure.json differs from the predetermined failure rule")


def check_scores(directory, rows):
    thresholds = check_lock(directory, rows)
    predictions = read_predictions(directory / "scores.csv", rows, "test")
    metrics = json.loads((directory / "metrics.json").read_text())
    auc = {}
    for method in METHODS:
        scores = [(r["label"], r[method]) for r in predictions]
        expected = compute(scores, thresholds[method])
        auc[method] = expected["auc"]
        reported = metrics[method]
        for key in ("tp", "fp", "fn", "tn"):
            require(type(reported[key]) is int and reported[key] == expected[key],
                    f"{method}: incorrect {key}")
        expected["recall"] = expected["tp"] / (expected["tp"] + expected["fn"])
        expected["fpr"] = expected["fp"] / (expected["fp"] + expected["tn"])
        for key in ("auc", "recall", "fpr"):
            require(type(reported[key]) in (int, float) and
                    math.isclose(reported[key], expected[key], rel_tol=0, abs_tol=1e-10),
                    f"{method}: incorrect {key}")
        print(method, json.dumps(expected, sort_keys=True))
    delta = metrics["ae_minus_baseline"]["auc"]
    require(type(delta) in (int, float) and
            math.isclose(delta, auc["ae"] - auc["baseline"], rel_tol=0, abs_tol=1e-10),
            "incorrect AUROC difference")
    check_failure(directory / "failure.json", predictions, thresholds["ae"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing exported evidence")
    parser.add_argument("--raw", type=Path, help="optional root with all ten original JPG folders")
    args = parser.parse_args()
    try:
        rows = check_manifest(args.directory / "manifest.csv")
        if args.raw:
            check_raw(args.raw, rows)
        check_scores(args.directory, rows)
    except (OSError, csv.Error, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.exit(1, f"Audit failed: {error}\n")
    print("Passed: inputs, split, validation, epoch, cutoffs, test metrics and failure selection.")


if __name__ == "__main__":
    main()
