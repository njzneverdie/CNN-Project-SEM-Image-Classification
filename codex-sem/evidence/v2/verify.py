"""Audit SEM-02 exports with the Python standard library alone."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from datetime import date
from hashlib import sha256
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "results" / "manifest.csv"
DATES = HERE / "dates.csv"
# Frozen review of the source tables, independent of the new predictions.
SOURCE_SHA = {
    MANIFEST: "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    DATES: "2506bf1d357b89a3cde44a745b66e76ac41b8b7da7a3f9b064dbef08dbcd25f0",
}
# Zero-based manifest rows. See AUDIT.md and AMENDMENT.md.
LINKS = [(44, 235), (204, 276), (310, 463), (311, 397), (326, 439), (422, 424), (304, 364)]
COMMON = ("brightness", "center", "knn", "detail", "local_mean", "local_max")
METHODS = {"date": COMMON + ("ae_mean", "ae_max"), "image": COMMON}
FOLDS = range(4)
TOL = 1e-10


def check(condition, message):
    if not condition:
        raise ValueError(message)


def table(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        check(set(fields.split()) <= set(names) and len(names) == len(set(names)),
              f"{path.name}: bad headers")
        for row in reader:
            check(None not in row and None not in row.values(), f"{path.name}:{reader.line_num}: truncated")
            yield row


def source():
    for name, expected in SOURCE_SHA.items():
        check(sha256(name.read_bytes()).hexdigest() == expected, f"Source changed: {name.name}")
    images = list(table(MANIFEST, "path sha256 label"))
    dates = list(table(DATES, "path date"))
    check(len(images) == len(dates) == 472, "Expected 472 unique originals")
    cohort = {}
    for r, d in zip(images, dates, strict=True):
        check(r["path"] == d["path"], "Date index and manifest disagree")
        if d["date"]:
            date.fromisoformat(d["date"])
            cohort[r["path"]] = dict(r, date=d["date"])
    days = {k: {r["date"] for r in cohort.values() if r["label"] == k} for k in ("films", "porous")}
    check(len(cohort) == 352 and Counter(r["label"] for r in cohort.values()) == {"films": 231, "porous": 121},
          "Unexpected eligibility")
    check(len(days["films"]) == 14 and len(days["porous"]) == 4
          and days["films"].isdisjoint(days["porous"]), "Unexpected date structure")
    return dates, cohort


def components(scheme, dates):
    # Graph traversal over all originals. Remove undated vertices only after traversal.
    graph = [set() for _ in dates]
    for i, j in LINKS:
        graph[i].add(j)
        graph[j].add(i)
    if scheme == "date":
        anchors = {}
        for i, r in enumerate(dates):
            if r["date"]:
                j = anchors.setdefault(r["date"], i)
                graph[i].add(j)
                graph[j].add(i)
    remaining = set(range(len(dates)))
    groups = set()
    while remaining:
        stack = [remaining.pop()]
        paths = set()
        while stack:
            i = stack.pop()
            if dates[i]["date"]:
                paths.add(dates[i]["path"])
            neighbors = remaining & graph[i]
            remaining -= neighbors
            stack.extend(neighbors)
        if paths:
            groups.add(frozenset(paths))
    return groups


def verify_splits(folder, dates, cohort):
    data = {scheme: {} for scheme in METHODS}
    for r in table(folder / "splits.csv", "scheme path label date group fold"):
        s, p = r["scheme"], r["path"]
        check(s in data and p in cohort and p not in data[s], f"Invalid split row: {s} {p}")
        check(r["date"] == cohort[p]["date"] and r["label"] == cohort[p]["label"],
              f"Source mismatch: {p}")
        check(r["group"].strip() and r["fold"] in ("0", "1", "2", "3"), f"Invalid assignment: {p}")
        data[s][p] = r
    for s, split in data.items():
        check(split.keys() == cohort.keys(), f"{s}: incomplete cohort")
        grouped = defaultdict(set)
        for p, r in split.items():
            grouped[r["group"]].add(p)
        expected = components(s, dates)
        check(set(map(frozenset, grouped.values())) == expected, f"{s}: wrong component membership")
        counts = {label: [0] * 4 for label in ("films", "porous")}
        for group in sorted(expected, key=lambda g: (-len(g), min(cohort[p]["sha256"] for p in g))):
            labels = {cohort[p]["label"] for p in group}
            check(len(labels) == 1, f"{s}: mixed component")
            label = labels.pop()
            loads = counts[label]
            fold = min(FOLDS, key=lambda k: (loads[k], k if label == "films" else -k))
            check({split[p]["fold"] for p in group} == {str(fold)}, f"{s}: wrong fold for {min(group)}")
            loads[fold] += len(group)
        check(all(min(c) > 0 for c in counts.values()), f"{s}: single-class fold")
        print(s, len(expected), "components", counts)
    return data


def number(value):
    x = float(value)
    check(math.isfinite(x), f"Nonfinite number: {value}")
    return x


def near(actual, expected, where):
    check(abs(number(actual) - expected) <= TOL, f"{where}: expected {expected}, got {actual}")


def metrics(scored):
    """All pairwise wins, equal date-pair weighting, and a tied-score ROC."""
    porous, films = ([r for r in scored if r["label"] == k] for k in ("porous", "films"))
    check(porous and films, "Both test classes required")
    counts = Counter()
    wins = Counter()
    for p in porous:
        for f in films:
            pair = (p["date"], f["date"])
            counts[pair] += 1
            wins[pair] += (p["score"] > f["score"]) + 0.5 * (p["score"] == f["score"])
    auc = sum(wins.values()) / sum(counts.values())
    by_date = math.fsum(wins[k] / n for k, n in counts.items()) / len(counts)
    # Maximum TPR before the next entire tie block would exceed the false-positive budget.
    limit = sorted((f["score"] for f in films), reverse=True)[len(films) // 20]
    best = sum(p["score"] > limit for p in porous) / len(porous)
    tp = sum(r["flag"] for r in porous)
    fp = sum(r["flag"] for r in films)
    return dict(auc=auc, day_auc=by_date, recall_at_5=best, tp=tp, fp=fp,
                tn=len(films)-fp, fn=len(porous)-tp)


def key(row):
    return row["scheme"], int(row["fold"]), row["method"]


def verify_predictions(folder, splits):
    batches = {(s, k, m): {"cal": {}, "test": {}} for s in METHODS for k in FOLDS for m in METHODS[s]}
    for row in table(folder / "predictions.csv", "scheme fold method role path label score p flag"):
        batch, role, p = key(row), row["role"], row["path"]
        check(batch in batches and role in batches[batch], f"Unexpected method, fold or role: {batch} {role}")
        rows = batches[batch][role]
        split = splits[batch[0]]
        check(p in split and p not in rows and row["label"] == split[p]["label"],
              f"{batch}: duplicate or mismatched image {p}")
        score = number(row["score"])
        check(score >= 0, f"{batch}: negative score")
        rows[p] = dict(row, score=score, date=split[p]["date"])
    expected = {}
    for batch, sets in batches.items():
        scheme, k, method = batch
        split = splits[scheme]
        cal, test = sets["cal"], sets["test"]
        paths = {p for p, r in split.items() if int(r["fold"]) == (k+1) % 4 and r["label"] == "films"}
        check(cal.keys() == paths and paths, f"{batch}: wrong calibration fold or class")
        check(test.keys() == {p for p, r in split.items() if int(r["fold"]) == k},
              f"{batch}: incomplete or incorrect test set")
        check(all(r["p"] == r["flag"] == "" for r in cal.values()), f"{batch}: calibration decisions")
        ordered = sorted(r["score"] for r in cal.values())
        for p, r in test.items():
            rank = 1 + len(ordered) - bisect_left(ordered, r["score"])
            near(r["p"], rank / (1+len(ordered)), f"{batch}: rank for {p}")
            flag = int(20*rank <= 1+len(ordered))
            check(r["flag"] == str(flag), f"{batch}: incorrect flag for {p}")
            r["flag"] = flag
        expected[batch] = metrics(test.values())
    for row in table(folder / "folds.csv", "scheme fold method auc day_auc recall_at_5 tp fp tn fn"):
        batch = key(row)
        check(batch in expected, f"Unknown or repeated metric row: {batch}")
        for field, value in expected.pop(batch).items():
            if isinstance(value, int):
                check(int(row[field]) == value, f"{batch}: incorrect {field}")
            else:
                near(row[field], value, f"{batch}: {field}")
    check(not expected, f"Missing fold summaries: {sorted(expected)}")
    print("Passed", len(batches), "fold summaries,",
          sum(len(x["cal"]) for x in batches.values()), "calibration and",
          sum(len(x["test"]) for x in batches.values()), "test predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        verify_predictions(args.directory, verify_splits(args.directory, *source()))
    except (ValueError, KeyError, csv.Error, OSError, OverflowError) as exc:
        parser.exit(1, f"Audit failed: {exc}\n")
