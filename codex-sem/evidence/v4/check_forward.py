"""Compare SEM-04 calendar and one-per-field refits to independent numerical reconstructions."""
import argparse
import csv
import sys
from collections import defaultdict, Counter
from datetime import date
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

sys.dont_write_bytecode = True
from check_scores import ROOT, MANIFEST, LINKS, SPLIT, SCORES, expected, inputs, read, require, schedule
import numpy as np


JULY = ROOT.parent / "v3/results/july.csv"
ARMS = {"raw5": "m05", "relative": "p025", "texture_ridge": "p025", "ratio": "p025"}
COLUMNS = [SCORES.index(m) for m in ARMS]


def membership():
    for path, digest in [
        (ROOT / "FORWARD_PLAN.md", "ed68e75c291d8ba2cc8f368c304f5e34c3f5ebd2cc57e73f00124c792f6bc920"),
        (ROOT / "STRESS_ADDENDUM.md", "99047653714c7c3415734a79300207efeb304359595609d4bcec653fe12a1ea9"),
        (JULY, "755bf0a8383d0cf59fbebaaaefce62da55d6c8d4df4ecfeee50a9d7b83e6930c"),
    ]:
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Expected source changed: {path}")
    day, all_plans = schedule()
    manifest = read(MANIFEST)
    by_path = {r["path"]: i for i, r in enumerate(manifest)}
    labels = {i: manifest[i]["label"] for i in day}
    july = {i for i in day if day[i] == "2015-07-01"}
    old = read(JULY)
    hard = july - {by_path[r["path"]] for r in old if int(r["flag"])}
    require(len(july) == 50 and len(hard) == 11, "Expected July cohort")
    # Use graph connectivity on the dated links, then compare to frozen image groups.
    adjacency = defaultdict(set)
    for r in read(LINKS):
        a, b = int(r["i"]), int(r["j"])
        if a in day and b in day:
            adjacency[a].add(b)
            adjacency[b].add(a)
    remaining = set(day)
    reps = set()
    while remaining:
        stack = [remaining.pop()]
        field = set(stack)
        while stack:
            new = adjacency[stack.pop()] & remaining
            stack.extend(new)
            remaining -= new
            field |= new
        reps.add(min(field, key=lambda i: manifest[i]["sha256"]))
    image_ids = {by_path[r["path"]] for r in read(SPLIT) if r["scheme"] == "image"
                 and manifest[by_path[r["path"]]]["sha256"] == r["group"]}
    require(reps == image_ids and len(reps) == 348 and hard <= reps, "Field roster")

    before = {i for i, d in day.items() if date.fromisoformat(d) < date(2015, 1, 1)}
    late = set(day) - before
    film = {i for i in before if labels[i] == "films"}
    require(max(day[i] for i in before) < min(day[i] for i in late), "Future reference")
    require(len(film) == 95 and len(before) == 145 and len(late) == 207, "Calendar split")
    groups = defaultdict(set)
    for i in film:
        groups[day[i]].add(i)
    buckets = [set() for _ in range(3)]
    for d in sorted(groups, key=lambda d: (-len(groups[d]), d)):
        _, c = min((len(ids), j) for j, ids in enumerate(buckets))
        buckets[c] |= groups[d]
    require(list(map(len, buckets)) == [35, 30, 30], "Calendar calibration counts")
    plans = {}
    for c, bucket in enumerate(buckets):
        plans["calendar", 0, c] = dict(film_bank=sorted(film - bucket), porous_bank=sorted(before-film),
                                       cal=sorted(bucket), test=sorted(late))
    for (offset, f, _, c), split in all_plans.items():
        if offset == 0:
            plans["representatives", f, c] = {tag: sorted(reps.intersection(ids))
                                               for tag, ids in split.items()}
    field = {by_path[r["path"]]: r["group"] for r in read(SPLIT) if r["scheme"] == "image"}
    for key, plan in plans.items():
        target = set(day) if key[0] == "calendar" else reps
        require(set().union(*plan.values()) == target and sum(map(len, plan.values())) == len(target),
                f"Not a partition: {key}")
        for attribute in (day, field):
            owners = {}
            for role, ids in plan.items():
                for i in ids:
                    require(owners.setdefault(attribute[i], role) == role, f"Role overlap: {key}")
    return day, labels, hard, july, plans


def compare(folder, name, columns, expected_rows, numeric=False):
    """Use exact comparison on memberships, counts and rational ranks. Float scores have tolerance."""
    header = columns.split()
    nkeys = len(header) - (len(ARMS) if numeric else 0)
    target = {}
    for row in expected_rows:
        key = tuple(map(str, row[:nkeys]))
        require(key not in target, f"Duplicate expected row {name}: {key}")
        target[key] = row[nkeys:]
    count = len(target)
    maximum = 0.
    with (folder / (name + ".csv")).open(newline="") as handle:
        source = csv.reader(handle, strict=True)
        require(next(source, None) == header, f"Wrong header: {name}")
        for row in source:
            key = tuple(row[:nkeys])
            require(len(header) == len(row) and key in target, f"Bad {name} row: {key}")
            value = target.pop(key)
            if numeric:
                delta = abs(np.array(row[nkeys:], float) - value)
                require(np.all(delta <= 1e-9), f"Different {name}: {key} error {delta}")
                maximum = max(maximum, delta.max())
    require(not target, f"Missing {name} rows: {len(target)}")
    print(name, count, f"rows, max absolute error {maximum:.3g}" if numeric else "rows identical")


def audit(cache, folder):
    raw, texture = inputs(cache)
    days, labels, hard, july, plans = membership()
    names = {"film_bank": "films", "porous_bank": "porous", "cal": "cal", "test": "test"}
    compare(folder, "roles", "setting fold cal id date label role",
            ((*k, i, days[i], labels[i], names[tag]) for k, plan in plans.items()
             for tag, ids in plan.items() for i in ids))
    scores = {tuple(k[:3]) + (k[4], k[3]): v[COLUMNS]
              for k, v in expected(raw, texture, days, plans)}
    compare(folder, "scores", "setting fold cal id role " + " ".join(ARMS),
            ((*k, *v) for k, v in scores.items()), True)
    # Compute all ranks from independently rebuilt float64 scores.
    counts = defaultdict(list)
    for k, plan in plans.items():
        cal = np.array([scores[(*k, i, "cal")] for i in plan["cal"]])
        for i in plan["test"]:
            ge = (cal >= scores[(*k, i, "test")]).sum(axis=0)
            for m, b in zip(ARMS, ge, strict=True):
                counts[k[0], k[1], m, i].append((int(b), len(cal)))
    decisions = []
    flags = defaultdict(dict)
    for (setting, f, m, i), rotations in counts.items():
        require(len(rotations) == 3, "Expected three rotations")
        r = ARMS[m]
        if r == "m05":
            rank = sorted(Fraction(1+b, 1+n) for b, n in rotations)[1]
            flag = int(sum(20*(1+b) <= 1+n for b, n in rotations) >= 2)
        else:
            b, n = map(sum, zip(*rotations))
            rank = Fraction(1+b, 1+n)
            flag = int(40*(1+b) <= 1+n)
        require(i not in flags[setting, m], "Overlapping test folds")
        flags[setting, m][i] = flag
        decisions.append((setting, f, m, r, i, days[i], labels[i], rank, flag))
    compare(folder, "decisions", "setting fold method rule id date label rank flag", decisions)
    summary, daily = [], []
    old = {(r["method"], int(r["id"])): int(r[ARMS[r["method"]]])
           for r in read(ROOT / "results/decisions.csv")
           if r["offset"] == "0" and r["method"] in ARMS}
    for (setting, m), pred in flags.items():
        key = (setting, m, ARMS[m])
        n, count = Counter(), Counter()
        dates = defaultdict(list)
        for i, flag in pred.items():
            n[labels[i]] += 1
            count[labels[i]] += flag
            dates[days[i], labels[i]].append(flag)
        if setting == "representatives":
            print(m, "changes vs evaluation-only collapse:", sum(old[m, i] != y for i, y in pred.items()))
        summary.append((*key, sum(pred[i] for i in hard), sum(pred[i] for i in july & pred.keys()),
                        len(july & pred.keys()), count["porous"], n["porous"], count["films"], n["films"]))
        for (d, label), values in dates.items():
            daily.append((*key, d, label, sum(values), len(values)))
    compare(folder, "days", "setting method rule date label flagged n", daily)
    compare(folder, "summary", "setting method rule hard july july_n tp n_pos fp n_neg", summary)
    print("Calendar calibration sizes:", [len(plans["calendar", 0, c]["cal"]) for c in range(3)])
    for method in ("ratio", "texture_ridge", "relative"):
        ties = Counter((label, str(rank)) for tag, _, m, _, _, _, label, rank, flag in decisions
                       if tag == "calendar" and m == method and flag)
        print(method, "calendar flagged by label and rank", dict(ties))
    for row in sorted(summary):
        print(*row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    audit(args.cache, args.folder)
