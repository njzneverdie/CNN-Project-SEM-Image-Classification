"""Audit the post-result normalization repair from source JPEGs, without the production scorer."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
from statistics import median
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import check_contrast as contrast
import check_views as view

HERE = Path(__file__).resolve().parent
PLAN = HERE / "RANGE_PLAN.md"
JULY = HERE.parent / "v3/results/july.csv"
LOCKS = {
    PLAN: "2f37da7ca1905800f402c14aa731cb194481547c9fb6e9db364ef7469ab0a2a1",
    JULY: "755bf0a8383d0cf59fbebaaaefce62da55d6c8d4df4ecfeee50a9d7b83e6930c",
    HERE / "contrast.csv": "c42416d61920d782a4b2e10033fa2c877328f8149cb9c388791446309c55cc90",
}
METHODS = ("local", "span")


def check(ok, where):
    if not ok:
        raise ValueError(str(where))


def roster():
    for path, h in LOCKS.items():
        check(view.digest(path) == h, f"Changed audit input {path}")
    manifest, dated, later = view.roster()
    by_path = {r["path"]: i for i, r in enumerate(manifest)}
    meta = {by_path[r["path"]]: (r["date"], r["label"]) for r in view.table(view.SPLIT)
            if r["scheme"] == "date"}
    cal = sorted(i for i, (d, label) in meta.items() if label == "films" and d < "2015-01-01")
    source = [r for r in view.table(view.ROLES) if r["setting"] == "calendar" and r["role"] == "cal"]
    check(sorted(int(r["id"]) for r in source) == cal, "Each historical film must occur exactly once")
    check(Counter(r["cal"] for r in source) == {"0": 35, "1": 30, "2": 30}, "Calibration rotations")
    check(set(meta) == set(dated) and all(meta[i][0][:4] == "2013" for i in cal), "Dates")
    check(Counter(meta[i][1] for i in later) == {"films": 136, "porous": 71}, "Future labels")
    july = {i for i in later if meta[i][0] == "2015-07-01"}
    hits = Counter()
    for r in view.table(JULY):
        hits[by_path[r["path"]]] += int(r["flag"])
    hard = {i for i, count in hits.items() if not count}
    check(set(hits) == july and len(july) == 50 and len(hard) == 11, "Missed subset")
    return manifest, meta, cal, later, july, hard


def quantile(x, p):
    # Use exact integer quantile indices instead of floating-point percentile positions.
    counts = np.bincount(x.ravel(), minlength=256).cumsum()
    index, rem = divmod((x.size - 1) * p, 100)
    lo, hi = counts.searchsorted([index, index + 1], side="right")
    return float(((100-rem)*lo + rem*hi) / 100)


def describe(x):
    lo, hi = quantile(x, 5), quantile(x, 95)
    old = contrast.independent(x)
    check(abs(old["white"] - hi) < 1e-10, "Inconsistent Q95")
    # Reconstruct the pooled squared residual, then divide by the squared percentile span.
    raw = old["local"] * max(1., old["white"])**2
    return dict(q05=lo, q95=hi, saturated_low=int((x == 0).sum()), saturated_high=int((x == 255).sum()),
                local=old["local"], span=raw / max(1., hi-lo)**2, pixel_digest=sha256(x.tobytes()).hexdigest())


def tests():
    contrast.self_test()
    for value in (0, 1, 80, 255):
        row = describe(np.full((35, 39), value, np.uint8))
        check(row["q05"] == row["q95"] == value and row["span"] == row["local"] == 0, "Flat")
        check(row["saturated_low"] == (value == 0) * 1365 and
              row["saturated_high"] == (value == 255) * 1365, "Clipped flat image")
    x = np.random.default_rng(405).integers(30, 101, size=(50, 60), dtype=np.uint8)
    original = describe(x)
    for y in (x - 20, x + 20, 2*x, 2*x + 20):
        actual = describe(y)
        check(abs(actual["span"] - original["span"]) < 1e-12, "Affine transformation")
    check(abs(describe(x + 20)["local"] - original["local"]) > 1e-6, "Insensitive old control")
    clipped = describe(np.clip(x.astype(int) + 180, 0, 255).astype(np.uint8))
    check(0 < clipped["saturated_high"] < x.size and abs(clipped["span"] - original["span"]) > 1e-6,
          "Clipping did not break invariance")
    floor = np.full_like(x, 40)
    floor[21:26, 28:34] = 0
    f = describe(floor)
    check(f["q95"] == f["q05"] == 40 and f["span"] > 0, "Nonconstant zero-span image")
    check(abs(describe(floor * 2)["span"] - 4*f["span"]) < 1e-12, "Unit floor must break gain invariance")
    check(quantile(np.arange(100), 5) == 4.95 and quantile(np.arange(100), 95) == 94.05,
          "Linear quantiles")
    ties = [0.] * 93 + [1., 2.]
    check([96 - bisect_left(ties, x) for x in (0., 1., 2., 3.)] == [96, 3, 2, 1], "Counting ties")
    print("Flat, ideal offset and gain, clipping and active-floor tests passed.", flush=True)


def reconstruct(root, manifest, cal, later):
    original = {int(r["id"]): float(r["local"]) for r in view.table(HERE / "contrast.csv")}
    records = {}
    for i in cal + later:
        raw = view.source(root, manifest[i])
        for op in (("cal",) if i in cal else view.OPS):
            x = view.resize(raw if op == "cal" else view.change(raw, op), (384, 192))
            values = describe(x)
            if op in ("cal", "identity"):
                check(abs(values["local"] - original[i]) <= 1e-12, f"Original feature mismatch {i}")
            records[op, i] = values
        if len(records) == 95 or len(records) % 280 == 95:
            print("Rebuilt", len(records), "JPEG views", flush=True)
    check(len(records) == 1544, "Query coverage")
    print("Rebuilt all", len(records), "JPEG views", flush=True)
    return records


def predict(meta, cal, later, july, hard, records):
    decisions, daily, summary = {}, {}, {}
    labels = np.array([meta[i][1] for i in later])
    dates = np.array([meta[i][0] for i in later])
    pos = labels == "porous"
    for method in METHODS:
        bank = sorted(records["cal", i][method] for i in cal)
        for op in view.OPS:
            scores = [records[op, i][method] for i in later]
            numerators = [96 - bisect_left(bank, s) for s in scores]
            flag = np.array([40*n <= 96 for n in numerators])
            if op == "identity":
                original = flag.copy()
            flip = flag != original
            gains, losses = flip & flag, flip & original
            for j, i in enumerate(later):
                decisions[method, op, i] = dict(rank=str(Fraction(numerators[j], 96)),
                    flag=int(flag[j]), original=int(original[j]), hard=int(i in hard))
            rates = []
            for date in np.unique(dates):
                select = dates == date
                label, = np.unique(labels[select])
                n, flagged = int(select.sum()), int(flag[select].sum())
                daily[method, op, date] = dict(label=label, n=n, flagged=flagged,
                                               flipped=int(flip[select].sum()))
                if label == "films":
                    rates.append(Fraction(flagged, n))
            tp, fp = int(flag[pos].sum()), int(flag[~pos].sum())
            summary[method, op] = dict(tp=tp, fp=fp, hard=int(flag[np.isin(later, list(hard))].sum()),
                july=int(flag[np.isin(later, list(july))].sum()), lost=int(losses[pos].sum()),
                gained=int(gains[pos].sum()), new_fp=int(gains[~pos].sum()), removed_fp=int(losses[~pos].sum()),
                flips=int(flip.sum()), worst_fpr=float(max(rates)), success=int(tp >= 40 and fp <= 6))
    return decisions, daily, summary


def rows(file, keys, select=None):
    indexed = {}
    with file.open(newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        check(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), f"Header {file}")
        for r in reader:
            check(None not in r and None not in r.values(), f"Malformed row {file}")
            if select is not None and not select(r):
                continue
            k = tuple(int(r[name]) if name == "id" else r[name] for name in keys)
            check(k not in indexed, f"Duplicate record {file} {k}")
            indexed[k] = {n: v for n, v in r.items() if n not in keys}
    return indexed


def compare(name, actual, expected, errors, subset=False):
    check(actual.keys() == expected.keys(), f"Wrong keys in {name}: {len(actual)} vs {len(expected)}")
    for k, ref in expected.items():
        row = actual[k]
        check((row.keys() >= ref.keys()) if subset else (row.keys() == ref.keys()), f"{name} columns")
        for col, target in ref.items():
            value = row[col]
            if isinstance(target, float):
                diff = abs(float(value)-target)
                check(diff <= (1e-10 if col in ("q05", "q95") else 1e-12), f"{name} {k} {col} error {diff}")
                errors[col] = max(errors[col], diff)
            else:
                check(value == str(target), f"{name} {k} {col} got {value} expected {target}")
    print(name, len(expected), "rows matched")


def verify_stress(folder, expected, errors):
    info = json.loads((folder / "design.json").read_text())
    ops = info["conditions"]
    check(ops and ops[0] == "identity" and set(ops) <= set(view.OPS) and
          len(ops) == len(set(ops)), "Stress condition list")
    for name in ("components.csv", "decisions.csv", "days.csv", "summary.csv"):
        check(view.digest(folder / name) == info["outputs"][name], f"Stress table {name}")
    features, decisions, days, summary = expected
    def local(r):
        return r["method"] == "local" and r.get("rule", "rank") == "rank"
    comp = rows(folder / "components.csv", ("condition", "id", "cal"), local)
    later = {k: v for k, v in features.items() if k[0] in ops}
    values = {(op, i, str(c)): dict(score=v["local"]) for (op, i), v in later.items() for c in range(3)}
    compare("Prior local components", comp, values, errors, True)
    pred = rows(folder / "decisions.csv", ("condition", "id"), local)
    values = {}
    for k, v in later.items():
        status = decisions["local", k[0], k[1]]
        values[k] = {**{col: v[col] for col in ("pixel_digest", "date", "label")},
                     **{col: status[col] for col in ("rank", "original", "flag")}}
    compare("Prior local ranks", pred, values, errors, True)
    for name, source, keys in (("days", days, ("condition", "date")), ("summary", summary, ("condition",))):
        saved = rows(folder / (name + ".csv"), keys, local)
        ref = {k[1:]: {n: x for n, x in v.items() if n != "success"}
               for k, v in source.items() if k[0] == "local" and k[1] in ops}
        compare("Prior " + name, saved, ref, errors, True)
    print("Stress overlap", len(ops), "of 7 conditions:", ", ".join(ops))


def diagnostics(meta, cal, later, records, decisions):
    for op, label, group in (("cal", "films", cal), ("identity", "films", later),
                             ("identity", "porous", later)):
        selected = [i for i in group if meta[i][1] == label]
        rows = [records[op, i] for i in selected]
        factor = median((max(1., r["q95"])/max(1., r["q95"]-r["q05"]))**2 for r in rows)
        print(op, label, len(rows), "median factor", factor,
              "score medians", [median(r[m] for r in rows) for m in METHODS])
        if op == "cal":
            print("Calibration second-highest scores", [sorted(r[m] for r in rows)[-2] for m in METHODS])
        else:
            pairs = Counter(tuple(decisions[m, op, i]["flag"] for m in METHODS) for i in selected)
            print("Original to span statuses", dict(pairs))
    print("Span minus20 flips", [i for i in later
          if decisions["span", "minus20", i]["flag"] != decisions["span", "identity", i]["flag"]])


def validate(folder, stress, state, records):
    manifest, meta, cal, later, july, hard = state
    names = ("RANGE_PLAN.md", "range_score.py", "contrast.py", "perturb.py", "results/roles.csv",
             "cases.csv", "pixels.csv", "contrast.csv", "magnification.csv", "../results/manifest.csv")
    inputs = {n: view.digest(HERE / n) for n in names}
    keys = dict(features=("condition", "id"), decisions=("method", "condition", "id"),
                days=("method", "condition", "date"), summary=("method", "condition"))
    outputs = {name+".csv": view.digest(folder / (name+".csv")) for name in keys}
    info = json.loads((folder / "design.json").read_text())
    check(info == dict(inputs=inputs, outputs=outputs), "Range design or table fingerprint mismatch")
    features = {k: dict(**r, date=meta[k[1]][0], label=meta[k[1]][1]) for k, r in records.items()}
    decisions, days, summary = predict(meta, cal, later, july, hard, records)
    expected = (features, decisions, days, summary)
    errors = defaultdict(float)
    for name, ref in zip(keys, expected, strict=True):
        compare(name, rows(folder / (name+".csv"), keys[name]), ref, errors)
    if stress:
        verify_stress(stress, expected, errors)
    else:
        print("Skipped separate stress comparison.")
    diagnostics(meta, cal, later, records, decisions)
    print("Maximum absolute deviations", dict(errors))
    print("Floor active (Q95-Q05 < 1)", sum(r["q95"] - r["q05"] < 1 for r in records.values()))
    for method in METHODS:
        changes = [summary[method, op]["flips"] for op in ("minus20", "plus20")]
        base = summary[method, "identity"]
        print(method, "offset flips", changes, "combined", sum(changes), "of 414",
              "identity TP/FP", base["tp"], base["fp"])
        if method == "local":
            check(sum(changes) == 49, "Original offset result changed")
        else:
            print("Offset reduction", sum(changes) < 49,
                  "joint offset/identity criterion", sum(changes) < 49 and bool(base["success"]))


def main(root, folder, stress):
    tests()
    state = roster()
    manifest, _, cal, later, _, _ = state
    records = reconstruct(root, manifest, cal, later)
    validate(folder, stress, state, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--stress", type=Path)
    args = p.parse_args()
    main(args.root, args.folder, args.stress)
