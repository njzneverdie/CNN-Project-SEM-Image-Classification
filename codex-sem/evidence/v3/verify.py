"""Independent SEM-03 checks. Only the Python standard library is required."""
import argparse
import csv
import hashlib
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "v2" / "results"
SOURCE = {
    HERE / "PROTOCOL.md": "229711a0e8e130672c33cfd80b88016b753a18486c9ce7b6ad2d80dd710415d6",
    V2 / "splits.csv": "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    V2 / "predictions.csv": "2affe772fe62ec4fb520b60bc91d2d96a04ccf573a18fc51483f6f248f770d2f",
}
METHODS = ("raw", "equalized", "percentile", "local_low", "local_high")
CONTROLS = {"detail": "raw", "local_max": "local_low"}
RULES = ("single", "pooled", "balanced", "median")
FOLDS = range(4)
ALPHA = Fraction(1, 20)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def near(actual, expected, where):
    check(abs(float(actual) - float(expected)) <= 1e-10,
          f"{where}: expected {expected}, got {actual}")


def table(file, fields):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        check(len(set(names)) == len(names) and set(fields.split()) <= set(names),
              f"Invalid headers in {file.name}")
        for row in reader:
            check(None not in row and None not in row.values(),
                  f"Malformed row in {file.name} at line {reader.line_num}")
            yield row


def sources():
    for path, expected in SOURCE.items():
        check(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
              f"Reviewed source changed: {path.name}")
    split = {r["path"]: r for r in table(V2 / "splits.csv", "path scheme date fold group label")
             if r["scheme"] == "date"}
    check(len(split) == 352 and Counter(r["label"] for r in split.values()) ==
          {"films": 231, "porous": 121}, "Unexpected eligible set")
    tests, films = {}, {}
    for f in FOLDS:
        tests[f] = {p for p, r in split.items() if int(r["fold"]) == f}
        films[f] = {p for p in tests[f] if split[p]["label"] == "films"}
    for field in ("group", "date"):
        values = [{split[p][field] for p in tests[f]} for f in FOLDS]
        check(sum(map(len, values)) == len(set.union(*values)), f"Shared test {field}")
    old = {(CONTROLS[r["method"]], int(r["fold"]), r["role"], r["path"]): r
           for r in table(V2 / "predictions.csv", "scheme method fold path role score p flag")
           if r["scheme"] == "date" and r["method"] in CONTROLS}
    return split, tests, films, old


def components(root, split, tests, films, old):
    banks = {(f, j): set() for f in FOLDS for j in FOLDS if f != j}
    for r in table(root / "banks.csv", "fold cal_fold path"):
        key, path = (int(r["fold"]), int(r["cal_fold"])), r["path"]
        check(key in banks and path not in banks[key], f"Invalid bank row: {key} {path}")
        banks[key].add(path)
    for (f, j), bank in banks.items():
        eligible = set.union(*(films[k] for k in FOLDS if k not in (f, j)))
        check(bank == eligible, f"Wrong reference films: test {f}, cal {j}")
    batches = {(m, f, j): {"cal": {}, "test": {}}
               for m in METHODS for f in FOLDS for j in FOLDS if j != f}
    for r in table(root / "components.csv", "method fold cal_fold role path score"):
        key = r["method"], int(r["fold"]), int(r["cal_fold"])
        role, path, score = r["role"], r["path"], float(r["score"])
        check(key in batches and role in ("cal", "test"), f"Unexpected role/rotation {key} {role}")
        scores = batches[key][role]
        check(path not in scores and math.isfinite(score) and score >= 0,
              f"Duplicate path or invalid score: {key} {path}")
        scores[path] = score
    for (m, f, j), batch in batches.items():
        cal, test = batch["cal"], batch["test"]
        check(cal.keys() == films[j] and test.keys() == tests[f],
              f"Wrong calibration or test set: {m}, test {f}, cal {j}")
        bank = banks[f, j]
        roles = [bank, cal.keys(), test.keys()]
        days = [{split[p]["date"] for p in role} for role in roles]
        check(len(bank) >= 5 and len(set.union(*days)) == sum(map(len, days)),
              f"Date leakage in expected bank/cal/test: {f}, {j}")
        if m in CONTROLS.values() and j == (f+1) % 4:
            for role, scores in batch.items():
                for p, score in scores.items():
                    near(score, old[m, f, role, p]["score"], f"SEM-02 {m} {role} {p}")
    return batches


def ranks(rotations, split, f, path):
    """Count exceedances directly, including ties. Keep fractions exact."""
    by_day = defaultdict(list)
    singles = {}
    for j, batch in rotations.items():
        test_score = batch["test"][path]
        above = 0
        for p, score in batch["cal"].items():
            ge = int(score >= test_score)
            by_day[split[p]["date"]].append(ge)
            above += ge
        singles[j] = Fraction(1 + above, 1 + len(batch["cal"]))
    n = sum(map(len, by_day.values()))
    daily = sum(Fraction(sum(v), len(v)) for v in by_day.values()) / len(by_day)
    return dict(single=singles[(f+1) % 4],
                pooled=Fraction(1 + sum(map(sum, by_day.values())), 1+n),
                balanced=(1 + n*daily) / (1+n),
                median=sorted(singles.values())[1])


def metrics(records):
    """Pairwise wins with half ties and a sweep of whole tied blocks."""
    pos = [score for y, score, _ in records if y]
    neg = [score for y, score, _ in records if not y]
    wins = sum((x > z) + .5*(x == z) for x in pos for z in neg)
    tp = sum(y and flag for y, _, flag in records)
    fp = sum(not y and flag for y, _, flag in records)
    hits = alarms = best = 0
    positive, negative = Counter(pos), Counter(neg)
    for value in sorted(positive.keys() | negative.keys(), reverse=True):
        alarms += negative[value]
        if alarms * 20 > len(neg):
            break
        hits += positive[value]
        best = hits
    return dict(tp=tp, fp=fp, tn=len(neg)-fp, fn=len(pos)-tp,
                auc=wins/(len(pos)*len(neg)), recall_at_5=best/len(pos))


def decisions(root, split, tests, old, batches):
    reported = {}
    for r in table(root / "decisions.csv", "method fold rule path rank flag"):
        key = r["method"], int(r["fold"]), r["rule"], r["path"]
        check(key not in reported, f"Duplicate decision {key}")
        reported[key] = r
    expected = {}
    for m in METHODS:
        for f in FOLDS:
            rotations = {j: batches[m, f, j] for j in FOLDS if j != f}
            records = {rule: [] for rule in RULES}
            for p in tests[f]:
                for rule, rank in ranks(rotations, split, f, p).items():
                    key = m, f, rule, p
                    r = reported.pop(key)
                    flag = int(rank <= ALPHA)
                    near(r["rank"], rank, key)
                    check(r["flag"] == str(flag), f"Incorrect flag {key}")
                    score = (rotations[(f+1) % 4]["test"][p] if rule == "single"
                             else -float(rank))
                    if m in CONTROLS.values() and rule == "single":
                        ref = old[m, f, "test", p]
                        near(rank, ref["p"], f"SEM-02 rank {key}")
                        check(str(flag) == ref["flag"], f"SEM-02 disagreement {key}")
                    records[rule].append((split[p]["label"] == "porous", score, flag))
            for rule, data in records.items():
                expected[m, f, rule] = metrics(data)
    check(not reported, "Unexpected decisions")
    return expected


def verify(root):
    split, tests, films, old = sources()
    batches = components(root, split, tests, films, old)
    expected = decisions(root, split, tests, old, batches)
    pending = expected.copy()
    for row in table(root / "folds.csv", "method fold rule auc recall_at_5 tp fp tn fn"):
        key = row["method"], int(row["fold"]), row["rule"]
        for field, value in pending.pop(key).items():
            if isinstance(value, int):
                check(int(row[field]) == value, f"Incorrect {field} {key}")
            else:
                near(row[field], value, f"{field} {key}")
    check(not pending, "Incomplete fold summary")
    count = sum(len(rows) for b in batches.values() for rows in b.values())
    print(f"Passed {len(batches)} rotations, {count} component scores, "
          f"{len(split)*len(METHODS)*len(RULES)} decisions, {len(expected)} fold summaries "
          "and both SEM-02 controls.")
    for m, rule in [("raw", "single"), ("equalized", "balanced")]:
        july = expected[m, 3, rule]
        tp, fp = [sum(expected[m, f, rule][k] for f in FOLDS) for k in ("tp", "fp")]
        recovery = july["tp"] >= 1 and july["fp"] <= 2 and tp >= 61 and fp <= 23
        print(f"{m}/{rule}: July {july['tp']}/50, fold-3 FP {july['fp']}/57, "
              f"total {tp}/121, FP {fp}/231, useful recovery={recovery}, pooled FPR<=5%={fp<=11}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    try:
        verify(parser.parse_args().directory)
    except (ValueError, KeyError, OSError, csv.Error, OverflowError) as exc:
        parser.exit(1, f"Audit failed: {exc}\n")
