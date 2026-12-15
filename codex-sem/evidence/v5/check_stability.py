"""Audit SEM-05 stability tables from cached arrays without importing either scorer."""
import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
from statistics import median

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import check_embeddings as emb
import check_views as view

HERE = Path(__file__).resolve().parent
JULY = HERE.parent / "v3/results/july.csv"
LOCKS = {
    JULY: "755bf0a8383d0cf59fbebaaaefce62da55d6c8d4df4ecfeee50a9d7b83e6930c",
    HERE / "contrast.csv": "c42416d61920d782a4b2e10033fa2c877328f8149cb9c388791446309c55cc90",
    HERE / "evaluate.py": "9b6a889438f4d919f5c92098ec98a75cb545e63ea7a1344eed6feaf14baad80b",
    HERE / "stability.py": "51f9942c12a138743b94b4920bce2e84fa76986deb9b41aeac05ed99701704e1",
}
RULES = {"texture": ("rank", "anchor"), "local": ("rank",), "pyramid": ("anchor",)}
TABLES = ("components", "decisions", "days", "summary", "stability")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def design(study, run, strict):
    for file, expected in {**view.LOCKS, **LOCKS}.items():
        check(view.digest(file) == expected, f"Reviewed file changed: {file}")
    info = json.loads((run / "design.json").read_text())
    ops = info["conditions"]
    check(ops and ops[0] == "identity" and len(set(ops)) == len(ops)
          and set(ops) <= set(view.OPS), "Expected unique conditions with identity first")
    check(not strict or set(ops) == set(view.OPS), "Missing conditions")
    source = {name: view.digest(HERE / name) for name in ("stability.py", "perturb.py", "FOLLOW_UP.md")}
    exports = {f"{n}.csv": view.digest(run / f"{n}.csv") for n in TABLES}
    check(info == dict(conditions=ops, source=source, outputs=exports,
                       study=view.digest(study / "design.json")), "Stability design or outputs changed")
    before = json.loads((study / "design.json").read_text())
    check(before["outputs"]["decisions.csv"] == view.digest(study / "decisions.csv"), "Old decisions")
    return ops, emb.check_inputs(study, False)


def inputs(study, base, pyramid, hashes):
    days, plans = emb.schedule(study)
    plans = {c: plans["calendar", 0, c] for c in range(3)}
    ids = np.array(sorted(days))
    lookup = {r["path"]: i for i, r in enumerate(emb.read(emb.MANIFEST))}
    label = {lookup[r["path"]]: r["label"] for r in emb.read(emb.SPLITS) if r["scheme"] == "date"}
    later = sorted(plans[0]["test"])
    july = {i for i in later if days[i] == "2015-07-01"}
    missed = july - {lookup[r["path"]] for r in emb.read(JULY) if r["flag"] == "1"}
    check(len(later) == 207 and len(july) == 50 and len(missed) == 11, "Unexpected subgroups")
    check(sum(label[i] == "porous" for i in later) == 71, "Class counts")
    texture = emb.base_vectors(base, ids)
    with np.load(pyramid, allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        check(str(z["source"]) == view.LOCKS[HERE / "zoom.py"], "Zoom source")
        pool = z["pyramid"]
        expected = emb.normalized_sum(np.stack([texture, z["level2"], z["level4"]]))
        np.testing.assert_allclose(pool, expected, rtol=0, atol=1e-12, equal_nan=False)
    local = {int(r["id"]): float(r["local"]) for r in emb.read(HERE / "contrast.csv")}
    full = {}
    for name, a in (("texture", texture), ("pyramid", pool), ("local", np.array([local[i] for i in ids]))):
        check(emb.array_hash(a) == hashes[name], f"Base feature digest {name}")
        full[name] = np.full((472,) + a.shape[1:], np.nan)
        full[name][ids] = a
    return days, plans, label, later, july, missed, full


def cached(folder, op, later):
    root = folder / op
    source = {k: view.LOCKS[HERE / k] for k in ("perturb.py", "contrast.py", "zoom.py", "FOLLOW_UP.md")}
    tag = dict(inputs=source, condition=op, manifest=view.LOCKS[view.MANIFEST])
    check(json.loads((root / "params.json").read_text()) == tag, f"Transform provenance {op}")
    batches = {f"batch-{s:03d}.npz": later[s:s+12] for s in range(0, len(later), 12)}
    check({f.name for f in root.glob("*.npz")} == set(batches), f"Batch coverage {op}")
    blocks = defaultdict(list)
    for filename, ids in batches.items():
        with np.load(root / filename, allow_pickle=False) as z:
            order = ("ids", "texture", "pyramid", "local", "pixel_digest")
            items = {k: z[k] for k in order}
            packed = b"".join(items[k].tobytes() for k in order)
            check(str(z["digest"]) == view.sha256(packed).hexdigest(), f"Batch integrity {filename}")
        np.testing.assert_array_equal(items["ids"], ids)
        check(items["ids"].dtype.kind in "iu", "Non-integer ID")
        for k in RULES:
            a = items[k]
            shape = (len(ids),) if k == "local" else (len(ids), 6208)
            check(a.shape == shape and np.isfinite(a).all(), f"Invalid cache values {k}")
            if k != "local":
                np.testing.assert_allclose(emb.norms(a), 1., rtol=0, atol=1e-6)
            blocks[k].append(a.astype(float))
        hashes = items["pixel_digest"]
        check(hashes.shape == (len(ids),) and all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes),
              "Malformed pixel digest")
        blocks["pixel_digest"].append(hashes)
    return {k: np.concatenate(parts) for k, parts in blocks.items()}


def compare(values, expected, where, errors):
    for col, want in expected.items():
        got = values[col]
        if isinstance(want, (float, np.floating)):
            diff = abs(float(got) - want)
            limit = 1e-12 if col.endswith("fpr") else 1e-10
            check(diff <= limit, f"{where} {col} got {got} wanted {want}")
            errors[col] = max(errors[col], float(diff))
        else:
            check(str(want) == got, f"{where} {col} got {got} wanted {want}")


def indexed(path, keys, original=False):
    rows = {}
    with path.open(newline="") as fp:
        reader = csv.DictReader(fp, strict=True)
        header = reader.fieldnames
        check(header and len(set(header)) == len(header), f"Duplicate columns {path}")
        for r in reader:
            check(None not in r and None not in r.values(), f"Malformed CSV {path}")
            if original and (r["setting"] != "calendar" or r["method"] not in RULES):
                continue
            if original:
                check(r["fold"] == "0", "Unexpected calendar fold")
            k = tuple(int(r[x]) if x in ("id", "cal") else r[x] for x in keys)
            check(k not in rows, f"Duplicate key {path} {k}")
            rows[k] = r
    return rows


def calc(query, base, plans):
    """Direct differences to the fixed banks, one distance per reference per query."""
    if base.ndim == 1:
        return [float(query)] * len(plans)
    early = sorted(set.union(*(p["films"] | p["porous"] for p in plans.values())))
    residual = base[early] - query
    d2 = dict(zip(early, np.einsum("ij,ij->i", residual, residual), strict=True))

    def log5(group):
        fifth = sorted(d2[i] for i in group)[4]
        check(fifth > 0 and math.isfinite(fifth), "Invalid fifth neighbor")
        return math.log(fifth) / 2
    return [log5(p["films"]) - log5(p["porous"]) for p in plans.values()]


def evaluate(scores, banks):
    over, margins = [], []
    for s, (refs, cut, scale) in zip(scores, banks, strict=True):
        over.append(len(refs) - bisect_left(refs, s))
        margins.append((s - cut) / scale)
    count = sum(len(items[0]) for items in banks)
    check(count == 95, "Incomplete calibration")
    rank = Fraction(sum(over) + 1, count + 1)
    center = median(margins)
    flags = {"rank": int(40 * (1 + sum(over)) <= count + 1),
             "anchor": int(sum(m > 0 for m in margins) >= 2)}
    return over, margins, rank, center, flags


def fixed(study, plans, days, later, full, errors):
    comp = indexed(study / "components.csv", ("method", "cal", "role", "id"), True)
    controls = indexed(study / "calibration.csv", ("method", "cal"), True)
    original = indexed(study / "decisions.csv", ("method", "id"), True)
    banks, flags = {}, {}
    for name, x in full.items():
        banks[name] = []
        for c, p in plans.items():
            refs, by_day = [], defaultdict(list)
            for role, ids in (("cal", p["cal"]), ("positive", p["porous"])):
                for i in ids:
                    restricted = dict(p, porous={j for j in p["porous"] if days[j] != days[i]})
                    score = calc(x[i], x, {c: restricted})[0]
                    k = (name, c, role, i)
                    stored = comp.pop(k)
                    compare(stored, {"score": score}, k, errors)
                    if role == "cal":
                        refs.append(float(stored["score"]))
                    else:
                        by_day[days[i]].append(score)
            m = math.fsum(median(v) for v in by_day.values()) / len(by_day)
            q1, q3, q95 = [emb.percentile(refs, q) for q in (25, 75, 95)]
            control = controls.pop((name, c))
            expect = dict(n=len(refs), q25=q1, q75=q3, q95=q95, maximum=max(refs),
                          source_center=m, iqr=max(q3-q1, 1e-12), anchor_cut=max(q95, (q95+m)/2))
            compare(control, expect, (name, c), errors)
            banks[name].append((sorted(refs), float(control["anchor_cut"]), float(control["iqr"])))
        for i in later:
            scores = calc(x[i], x, plans)
            for c, s in enumerate(scores):
                compare(comp.pop((name, c, "test", i)), {"score": s}, (name, c, i), errors)
            _, _, rank, anchor, status = evaluate(scores, banks[name])
            compare(original.pop((name, i)), dict(rank=rank, anchor=anchor,
                    rank_flag=status["rank"], anchor_flag=status["anchor"]), (name, i), errors)
            flags[name, i] = status
    check(not (comp or controls or original), "Unexpected source rows")
    return banks, flags


def aggregate(flags, old, labels, dates, july, missed):
    positive = labels == "porous"
    changed = flags != old
    daily, rates = {}, []
    for day in np.unique(dates):
        mask = dates == day
        label, = np.unique(labels[mask])
        counts = dict(label=label, n=int(mask.sum()), flagged=int(flags[mask].sum()),
                      flipped=int(changed[mask].sum()))
        daily[day] = counts
        if label == "films":
            rates.append(Fraction(counts["flagged"], counts["n"]))
    gains, losses = changed & flags, changed & old
    summary = dict(hard=int(flags[missed].sum()), july=int(flags[july].sum()),
                   tp=int(flags[positive].sum()), fp=int(flags[~positive].sum()),
                   flips=int(changed.sum()), lost=int(losses[positive].sum()),
                   gained=int(gains[positive].sum()), new_fp=int(gains[~positive].sum()),
                   removed_fp=int(losses[~positive].sum()), day_fpr=float(sum(rates)/len(rates)),
                   worst_fpr=float(max(rates)))
    return daily, summary


def audit(base, pyramid, study, cache, run, strict=False):
    ops, hashes = design(study, run, strict)
    days, plans, label, later, july, missed, full = inputs(study, base, pyramid, hashes)
    errors = defaultdict(float)
    banks, original = fixed(study, plans, days, later, full, errors)
    arm = ("condition", "method", "rule")
    keys = dict(components=("condition", "method", "id", "cal"), decisions=arm+("id",),
                days=arm+("date",), summary=arm, stability=("method", "rule", "id"))
    tables = {k: indexed(run / f"{k}.csv", v) for k, v in keys.items()}
    counts = {k: len(t) for k, t in tables.items()}

    def verify(table, idx, **values):
        row = tables[table].pop(idx)
        check(row.keys() == set(keys[table]) | values.keys(), f"Unexpected columns {table}")
        compare(row, values, (table, idx), errors)

    dates = np.array([days[i] for i in later])
    labels = np.array([label[i] for i in later])
    masks = [np.array([i in subset for i in later]) for subset in (july, missed)]
    per_image = defaultdict(dict)
    for op in ops:
        features = cached(cache, op, later)
        for name, rules in RULES.items():
            if op == "identity":
                np.testing.assert_allclose(features[name], full[name][later], atol=1e-6, rtol=0)
            for j, i in enumerate(later):
                scores = calc(features[name][j], full[name], plans)
                over, margins, rank, center, flags = evaluate(scores, banks[name])
                for c, s in enumerate(scores):
                    verify("components", (op, name, i, c), score=s, over=over[c], margin=margins[c])
                for rule in rules:
                    old = original[name, i][rule]
                    check(op != "identity" or old == flags[rule], f"Identity flip {name} {rule} {i}")
                    verify("decisions", (op, name, rule, i), date=days[i], label=label[i], rank=rank,
                           anchor=center, original=old, flag=flags[rule],
                           pixel_digest=features["pixel_digest"][j])
                    per_image[name, rule, i][op] = flags[rule]
            for rule in rules:
                current = np.array([per_image[name, rule, i][op] for i in later], dtype=bool)
                previous = np.array([original[name, i][rule] for i in later], dtype=bool)
                daily, totals = aggregate(current, previous, labels, dates, *masks)
                for day, values in daily.items():
                    verify("days", (op, name, rule, day), **values)
                verify("summary", (op, name, rule), **totals)
        print("Checked", op, "including 207 images and 4 operating points", flush=True)
    for k, flags in per_image.items():
        name, rule, i = k
        changed = sum(f != original[name, i][rule] for f in flags.values())
        verify("stability", k, label=label[i], date=days[i], flips=changed, **flags)
    check(not any(tables.values()), "Unexpected rows left in tables")
    print("COMPLETE" if len(ops) == len(view.OPS) else "PARTIAL", len(ops), "of", len(view.OPS))
    print("Verified rows", counts)
    print("Maximum absolute deviations", dict(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "pyramid", "study", "cache", "run"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    audit(args.base, args.pyramid, args.study, args.cache, args.run, args.require_complete)
