"""Check archived SEM-05 stress predictions and summaries using only the Python standard library."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OPS = ("identity", "minus20", "plus20", "gamma08", "gamma125", "blur", "rotate180")
RULES = {"local": ("rank",), "texture": ("rank", "anchor"), "pyramid": ("anchor",)}
SOURCES = {
    "FOLLOW_UP.md": "60589f88ee29eeb8e1aded277ad3f310df434f5edacea20d0a31ce14a727be75",
    "perturb.py": "aa451754f2e1568e59fd300099d7a47048e192e0264a98edcf0ecf0ec6e0e49b",
    "stability.py": "51f9942c12a138743b94b4920bce2e84fa76986deb9b41aeac05ed99701704e1",
}
LOCKS = {
    **SOURCES,
    "results/design.json": "81c303256d828c1aa6921ba31d1b17cfe4d2a8b6cefc4d67fdced03a0a6bd035",
    "pixels.csv": "67ede74ead96a272426f9ae4f4a33e9af0483979960498bd1abef4c281013fd6",
    "cases.csv": "2ece6d9c5f9eb185b954ac626a0667b27ef13c54aa8bce5ad70cf6fe890876ac",
    "range/features.csv": "d149eb4e0f015585b8c0ec6e2ad206e8da5182bcb86de321f20ba348a9d2eefc",
    "range/decisions.csv": "15c01e8d573e9ab8154eb50a12666e05c2503cbefba6953663b7984ea325013c",
}
KEYS = {
    "components": "condition method id cal",
    "decisions": "condition method rule id",
    "days": "condition method rule date",
    "summary": "condition method rule",
    "stability": "method rule id",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read(file):
    with file.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        fields = rows.fieldnames
        check(fields and len(fields) == len(set(fields)), f"Invalid header {file}")
        for r in rows:
            check(None not in r and None not in r.values(), f"Malformed row {file} {rows.line_num}")
            yield r


def index(rows, keys):
    lookup = {}
    columns = keys.split()
    for row in rows:
        key = tuple(row[k] for k in columns)
        check(key not in lookup, f"Duplicate row {key}")
        lookup[key] = row
    return lookup


def metadata(run, partial):
    for name, expected in LOCKS.items():
        check(digest(HERE / name) == expected, f"Changed reference {name}")
    study = json.loads((HERE / "results/design.json").read_text())
    for name, expected in study["outputs"].items():
        check(digest(HERE / "results" / name) == expected, f"Changed main table {name}")
    info = json.loads((run / "design.json").read_text())
    ops = info["conditions"]
    check(ops and ops[0] == "identity" and len(ops) == len(set(ops)) and set(ops) <= set(OPS),
          "Expected identity followed by unique, known conditions")
    check(partial or set(ops) == set(OPS), "Incomplete stress archive. Use --partial only for interim checks.")
    files = {f"{k}.csv": digest(run / f"{k}.csv") for k in KEYS}
    check(info == dict(conditions=ops, source=SOURCES, outputs=files, study=LOCKS["results/design.json"]),
          "Study, code or table digest mismatch")
    return ops


def calendar(name):
    return [r for r in read(HERE / "results" / f"{name}.csv") if r["setting"] == "calendar"]


def calibration():
    # Linear interpolation on the ordered calibration scores, without NumPy.
    def quantile(values, percent):
        j, rem = divmod((len(values) - 1) * percent, 100)
        return (values[j] * (100-rem) + values[j+1] * rem) / 100

    roles = index(calendar("roles"), "cal id")
    src = index(calendar("components"), "method cal role id")
    stored = index(calendar("calibration"), "method cal")
    banks = {}
    for m in RULES:
        for c, n in zip("012", (35, 30, 30)):
            refs, positives = [], defaultdict(list)
            for (fold, i), role in roles.items():
                if fold != c or role["role"] not in ("cal", "porous"):
                    continue
                check(role["date"] < "2015", "Future calibration")
                if role["role"] == "cal":
                    refs.append(float(src[m, c, "cal", i]["score"]))
                else:
                    positives[role["date"]].append(float(src[m, c, "positive", i]["score"]))
            check(len(refs) == n and len(positives) == 2, "Reference inventory")
            refs.sort()
            q1, q3, q95 = (quantile(refs, p) for p in (25, 75, 95))
            center = sum(median(day) for day in positives.values()) / 2
            cut = max(q95, (q95 + center) / 2)
            scale = max(q3-q1, 1e-12)
            rec = stored[m, c]
            check(abs(cut-float(rec["anchor_cut"])) <= 1e-12 and abs(scale-float(rec["iqr"])) <= 1e-12,
                  f"Calibration mismatch {m} {c}")
            # Use the original serialized cut and scale for the exact sign check.
            banks[m, c] = refs, float(rec["anchor_cut"]), float(rec["iqr"])
    return src, banks


def compare(name, key, row, expected):
    check(set(row) == set(expected) | set(KEYS[name].split()), f"Unexpected fields {name} {key}")
    for field, value in expected.items():
        actual = row[field]
        if isinstance(value, float):
            ok = abs(float(actual)-value) <= 1e-12
        else:
            ok = actual == str(value)
        check(ok, f"{name} {key} {field} expected {value} received {actual}")


def audit(folder, ops):
    tables = {name:index(read(folder / f"{name}.csv"), keys) for name, keys in KEYS.items()}
    cases = {r["id"]:r for r in read(HERE / "cases.csv")}
    hard = {i for i, r in cases.items() if r["hard"] == "1"}
    july = {i for i, r in cases.items() if r["date"] == "2015-07-01"}
    pos = {i for i, r in cases.items() if r["label"] == "porous"}
    neg = set(cases) - pos
    check(len(pos) == 71 and len(neg) == 136 and len(hard) == 11 and len(july) == 50 and hard <= july <= pos,
          "Unexpected calendar roster")
    by_day = defaultdict(set)
    for i, row in cases.items():
        by_day[row["date"]].add(i)
    check(len(by_day) == 8, "Calendar dates")
    pixels = index(read(HERE / "pixels.csv"), "condition id")
    local = index(read(HERE / "range/features.csv"), "condition id")
    control = index((r for r in read(HERE / "range/decisions.csv") if r["method"] == "local"), "condition id")
    original = index(calendar("decisions"), "method id")
    src, banks = calibration()
    expected = {name:{} for name in KEYS}
    for m, rules in RULES.items():
        flags = defaultdict(set)
        for op in ops:
            for i, case in cases.items():
                over, margins = 0, []
                for c in "012":
                    k = op, m, i, c
                    score = float(tables["components"][k]["score"])
                    check(math.isfinite(score), f"Nonfinite score {k}")
                    if op == "identity":
                        check(abs(score-float(src[m,c,"test",i]["score"])) <= 1e-6, f"Original score {k}")
                    if m == "local":
                        check(abs(score-float(local[op,i]["local"])) <= 1e-12, f"Grayscale score {k}")
                    ref, cut, scale = banks[m,c]
                    count = len(ref)-bisect_left(ref,score)
                    margin = (score-cut) / scale
                    expected["components"][k] = dict(score=score, over=count, margin=margin)
                    over += count
                    margins.append(margin)
                rank = Fraction(over + 1, 96)
                anchor = median(margins)
                ph = pixels[op,i]["pixel_digest"]
                check(ph == local[op,i]["pixel_digest"], f"Query digest {op} {i}")
                for rule in rules:
                    base = int(original[m,i][rule+"_flag"])
                    flag = int(rank <= Fraction(1,40) if rule == "rank" else anchor > 0)
                    check(base == int(case[m+"_"+rule]), f"Original case {m} {rule} {i}")
                    check(op != "identity" or base == flag, "Identity flip")
                    if m == "local":
                        check((str(rank),str(flag)) == (control[op,i]["rank"],control[op,i]["flag"]),
                              f"Grayscale control {op} {i}")
                    expected["decisions"][op,m,rule,i] = dict(date=case["date"], label=case["label"],
                        rank=rank, anchor=anchor, original=base, flag=flag, pixel_digest=ph)
                    if flag:
                        flags[rule,op].add(i)
        for rule in rules:
            before = flags[rule,"identity"]
            for op in ops:
                hits = flags[rule,op]
                added, removed = hits-before, before-hits
                changed = hits ^ before
                rates = []
                for date, group in by_day.items():
                    label, = {cases[i]["label"] for i in group}
                    flagged = len(group & hits)
                    if label == "films":
                        rates.append(Fraction(flagged,len(group)))
                    expected["days"][op,m,rule,date] = dict(label=label, n=len(group),
                        flagged=flagged, flipped=len(group & changed))
                check(len(rates) == 6, "Film days")
                expected["summary"][op,m,rule] = dict(hard=len(hard & hits), july=len(july & hits),
                    tp=len(pos & hits), fp=len(neg & hits), flips=len(changed), lost=len(removed & pos),
                    gained=len(added & pos), new_fp=len(added & neg), removed_fp=len(removed & neg),
                    day_fpr=float(sum(rates)/6), worst_fpr=float(max(rates)))
            for i, r in cases.items():
                calls = {op:int(i in flags[rule,op]) for op in ops}
                expected["stability"][m,rule,i] = dict(label=r["label"], date=r["date"],
                    flips=sum(f != calls["identity"] for f in calls.values()), **calls)
    for name, rows in tables.items():
        check(rows.keys() == expected[name].keys(), f"Missing or extra rows {name}")
        for key, row in rows.items():
            compare(name,key,row,expected[name][key])
    return tables, expected


def self_test(tables, expected):
    rejected = 0
    for name, rows in tables.items():
        key = next(iter(rows))
        row = rows[key]
        values = expected[name][key]
        for field in [*values, None]:
            broken = row.copy()
            if field is None:
                broken["unexpected"] = "1"
            else:
                broken[field] = "nan" if isinstance(values[field],float) else "wrong"
            try:
                compare(name,key,broken,values)
            except ValueError:
                rejected += 1
            else:
                raise AssertionError(f"Accepted damaged {name} {field}")
        try:
            index([row,row],KEYS[name])
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("Duplicate logical key accepted")
    print(f"Rejected {rejected} damaged rows and five duplicate keys in memory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--partial",action="store_true",help="Allow named subsets starting with identity")
    parser.add_argument("--self-test",action="store_true",help="Exercise in-memory comparison guards")
    args = parser.parse_args()
    conditions = metadata(args.folder,args.partial)
    actual, recomputed = audit(args.folder,conditions)
    if args.self_test:
        self_test(actual,recomputed)
    print("COMPLETE" if len(conditions)==len(OPS) else "PARTIAL",len(conditions),"of 7",*conditions)
    print("Verified", {name:len(rows) for name,rows in actual.items()})
