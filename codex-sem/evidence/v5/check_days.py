"""Audit SEM-05 source-day deletions and exact date resampling without day_effects."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
from statistics import median

for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import evaluate as e

ARMS = (("texture", "rank"), ("texture", "anchor"), ("local", "rank"), ("pyramid", "anchor"))
PLAN = "9e1b1a554f9169b134996e12e7036d0cbc964c80a1a50bc513bbf8bd0b5f5504"
KEYS = {"omissions": "method rule omitted", "changes": "method rule omitted id",
        "cases": "method rule id", "redistribution": "method rule"}
MAIN = ("roles", "components", "calibration", "decisions", "summary", "days", "folds")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with path.open(newline="") as fp:
        data = csv.DictReader(fp, strict=True)
        check(data.fieldnames and len(data.fieldnames) == len(set(data.fieldnames)),
              f"Empty or duplicate headers in {path.name}")
        return list(data)


def index(records, fields):
    keys = fields.split()
    out = {tuple(r[k] for k in keys): r for r in records}
    check(len(out) == len(records), f"Duplicate identity for {fields}")
    return out


def verify_design(main, days, design):
    def hashes(folder, names):
        return {k + ".csv": e.digest(folder / (k + ".csv")) for k in names}

    source = main / "design.json"
    check(json.loads(source.read_text()) == dict(design, outputs=hashes(main, MAIN)),
          "Inconsistent main results or feature hashes")
    extra = {k: e.digest(e.HERE / k) for k in ("DAY_PLAN.md", "day_effects.py", "contrast.csv")}
    check(extra["DAY_PLAN.md"] == PLAN, "Changed plan")
    expected = dict(design, inputs={**design["inputs"], **extra}, main_design=e.digest(source),
                    outputs=hashes(days, KEYS))
    check(json.loads((days / "design.json").read_text()) == expected, "Invalid day analysis hashes")


def roster(main, meta):
    # Read the main rotation table and compare its entire calendar split to SEM-04.
    def calendar(path):
        return [r for r in read(path) if r["setting"] == "calendar"]

    old = index(calendar(e.HERE / "../v4/forward/roles.csv"), "cal id")
    current = index(calendar(main / "roles.csv"), "cal id")
    check(old.keys() == current.keys() and len(old) == len(meta) * 3, "Calendar role coverage")
    groups = defaultdict(list)
    for (j, identifier), r in current.items():
        i = int(identifier)
        legacy = old[j, identifier]
        check(r["fold"] == "0" and r["role"] == legacy["role"]
              and r["date"] == legacy["date"] == meta[i]["date"]
              and legacy["label"] == meta[i]["label"], "Calendar role or metadata mismatch")
        groups[int(j), r["role"]].append(i)
    return groups, index(calendar(main / "decisions.csv"), "method id"), index(
        calendar(main / "days.csv"), "method rule date")


def rotations(groups, omitted, meta):
    def group(j, name):
        return np.array([i for i in groups[j, name] if meta[i]["date"] != omitted], dtype=int)
    return [tuple(group(j, role) for role in ("films", "porous", "cal", "test")) for j in range(3)]


def scores(method, rule, x, meta, folds):
    """Use the main scorer's matrix products and partial sorting for this cross-check."""
    parts = defaultdict(list)
    for film, porous, cal, test in folds:
        if rule == "anchor":
            _, _, block = e.component(meta, x, film, porous, cal, test)
            terms = block["anchor"]
        else:
            queries = np.r_[cal, test]
            raw = x[queries] if method == "local" else e.logratio(x, queries, film, porous)
            calibration = np.sort(raw[:len(cal)])
            # searchsorted(left) counts ties as exceedances, even for an empty calibration.
            terms = len(cal) - np.searchsorted(calibration, raw[len(cal):], side="left")
        for i, term in zip(test, terms, strict=True):
            parts[int(i)].append(term)
    check(all(len(v) == 3 for v in parts.values()), "Incomplete rotation terms")
    if rule == "anchor":
        return {i: float(median(v)) for i, v in parts.items()}
    denom = 1 + sum(len(fold[2]) for fold in folds)
    return {i: Fraction(1 + int(sum(v)), denom) for i, v in parts.items()}


def calls(rule, score):
    return {i for i, v in score.items() if (40 * v <= 1 if rule == "rank" else v > 0)}


def totals(hits, old, pos, neg, july, hard):
    p, f = hits & pos, hits & neg
    return dict(tp=len(p), fp=len(f), fn=len(pos - p), tn=len(neg - f), hard=len(hard & p),
                july=len(july & p), gained=len(p - old), lost=len((pos & old) - p),
                added_fp=len(f - old), removed_fp=len((neg & old) - f),
                hard_gained=len((hard & p) - old), hard_lost=len((hard & old) - p),
                success=int(len(p) >= 40 and len(f) * 20 < len(neg)))


def resample(arm, dates, daily, hits, meta):
    """Explicit ordered date index grids and Cartesian product, independent of histograms."""
    result = {}
    matrix = {}
    for label, prefix, expected_n in (("porous", "tpr", 2), ("films", "fpr", 6)):
        groups = []
        for date in sorted(dates):
            ids = dates[date]
            actual, = {meta[i]["label"] for i in ids}
            if actual != label:
                continue
            row = daily[(*arm, date)]
            pair = len(ids & hits), len(ids)
            check(row["label"] == label and pair == (int(row["flagged"]), int(row["n"])),
                  f"Main day mismatch {arm} {date}")
            groups.append(pair)
        n = len(groups)
        check(n == expected_n, "Unexpected number of test dates")
        grid = np.indices((n,) * n).reshape(n, -1)
        counts = np.asarray(groups, dtype=np.int64)[grid].sum(axis=0)
        matrix[label] = counts
        # Return the exact numerator and denominator of each observed quantile.
        values = counts[:, 0] / counts[:, 1]
        quantiles = np.quantile(values, [.025, .5, .975], method="inverted_cdf")
        for suffix, q in zip(("q025", "q50", "q975"), quantiles, strict=True):
            num, den = counts[np.flatnonzero(values == q)[0]]
            result[prefix + "_" + suffix] = Fraction(int(num), int(den))
    a, b = matrix["porous"], matrix["films"]
    good_p = a[:, 0] * 71 >= 40 * a[:, 1]
    good_f = b[:, 0] * 20 < b[:, 1]
    joint = np.logical_and.outer(good_p, good_f)
    check(joint.shape == (4, 46656), "Unexpected ordered sample space")
    return dict(result, samples=joint.size, tp_pass=int(good_p.sum()) * len(b),
                fp_pass=int(good_f.sum()) * len(a), joint_pass=int(joint.sum()),
                joint_share=Fraction(int(joint.sum()), joint.size))


def audit(meta, features, july, hard, main, tables):
    groups, fixed, daily = roster(main, meta)
    source, later = defaultdict(set), defaultdict(set)
    for i, r in meta.items():
        (source if r["date"] < "2015-01-01" else later)[r["date"]].add(i)
    test = set.union(*later.values())
    pos = {i for i in test if meta[i]["label"] == "porous"}
    neg = test - pos
    check((len(source), len(pos), len(neg), len(hard), len(july)) == (10, 71, 136, 11, 50),
          "Unexpected roster")
    largest = 0.
    checked = 0

    def compare(name, key, **expected):
        nonlocal largest
        row = tables[name].pop(tuple(map(str, key)))
        check(set(row) == set(KEYS[name].split()) | set(expected), f"Unexpected fields in {name}")
        for field, val in expected.items():
            if isinstance(val, float):
                err = abs(val - float(row[field]))
                ok = err <= 1e-10 and (val > 0) == (float(row[field]) > 0)
                largest = max(largest, err)
            else:
                ok = row[field] == str(val)
            check(ok, f"Mismatch in {name} {key} {field}")

    for arm in ARMS:
        method, rule = arm
        outcomes, unavailable = {}, []
        for day in ["full", *sorted(source)]:
            removed = source.get(day, set())
            label, = {meta[i]["label"] for i in removed} if removed else {""}
            folds = rotations(groups, day, meta)
            counts = [len(x[2]) for x in folds]
            spec = dict(label=label, removed=len(removed), n_positive=len(folds[0][1]),
                        **{f"cal_n{j}": n for j, n in enumerate(counts)})
            reason = None
            if rule == "anchor" and not all(counts):
                reason = "empty_calibration"
            if rule == "anchor" and len({meta[i]["date"] for i in folds[0][1]}) == 1:
                reason = "single_porous_day"
            if reason:
                unavailable.append(day)
                blank = dict.fromkeys(totals(set(), set(), pos, neg, july, hard), "")
                compare("omissions", (*arm, day), **spec, status=reason, **blank)
                continue
            score = scores(method, rule, features[method], meta, folds)
            check(score.keys() == test, f"Wrong test set {arm} {day}")
            hits = calls(rule, score)
            if day == "full":
                old = hits
                for i, value in score.items():
                    row = fixed[method, str(i)]
                    ref = Fraction(row[rule]) if rule == "rank" else float(row[rule])
                    check(abs(ref - value) <= (0 if rule == "rank" else 1e-10)
                          and int(row[rule + "_flag"]) == int(i in old), "Main decision mismatch")
                compare("redistribution", arm, **resample(arm, later, daily, hits, meta))
            else:
                outcomes[day] = hits
                for i in test:
                    compare("changes", (*arm, day, i), date=meta[i]["date"], label=meta[i]["label"],
                            hard=int(i in hard), base_flag=int(i in old), flag=int(i in hits),
                            score=score[i])
                    checked += 1
            compare("omissions", (*arm, day), **spec, status="ok",
                    **totals(hits, old, pos, neg, july, hard))
        check(len(outcomes) == (10 if rule == "rank" else 7), "Unexpected omission coverage")
        for i in hard:
            base = int(i in old)
            flags = {day: int(i in marked) for day, marked in outcomes.items()}
            compare("cases", (*arm, i), base_flag=base, available=len(flags), flagged=sum(flags.values()),
                    min_flag=min(flags.values()), max_flag=max(flags.values()),
                    flipped_dates="|".join(d for d, y in flags.items() if y != base),
                    unavailable_dates="|".join(unavailable))
    check(checked == 7038 and not any(tables.values()), "Unexpected rows or sample count")
    print("Verified all four day tables,", checked, "omission decisions and 186624 samples per arm.")
    print("Maximum absolute omission anchor error", largest)


def main(base, pyramid, results, days):
    meta, features, july, hard, design = e.inputs(base, e.HERE / "contrast.csv", pyramid)
    verify_design(results, days, design)
    tables = {name: index(read(days / (name + ".csv")), key) for name, key in KEYS.items()}
    audit(meta, features, july, hard, results, tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "pyramid", "results", "days"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    main(args.base, args.pyramid, args.results, args.days)
