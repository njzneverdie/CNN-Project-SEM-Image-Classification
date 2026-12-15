"""Read-only calendar scale audit, independent of the fitting and evaluation modules."""
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import groupby
import json
import math
import os
from pathlib import Path
import sys

for var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
E = HERE.parent
METHODS = ("texture", "pyramid", "zoom2", "zoom4", "physical", "minimum")
KEYS = dict(components="cal method role id", calibration="cal method",
            decisions="method id", days="method rule date", summary="method rule",
            mismatch="cal role id bank")


def require(ok, details):
    if not ok:
        raise ValueError(details)


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        data = csv.DictReader(f)
        require(len(set(data.fieldnames)) == len(data.fieldnames), path)
        return list(data)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_design(main, match, mag):
    old = E / "v4/results/design.json"
    require(digest(old) == "31456f852db5033c48d6f4ba2f8806a351a5bcfb0e62baa0238d0534ed163756", old)
    for name, h in json.loads(old.read_text())["inputs"].items():
        require(digest(E / name) == h, name)
    known = {"../v4/forward/roles.csv": "2408c00a80c9639a249f63bfec66a8e0bf0768d756dd829dec4be852c220c890",
             "../v4/forward/decisions.csv": "9997a9756667809d44b9e1fc9d0aa1aeba8ad019a1d70bfeb83604190526a34e",
             "magnification.csv": "3f2d256babd168346456502dcfa3ca2f68619ce79c917412134179bc2448e05b",
             "FOLLOW_UP.md": "60589f88ee29eeb8e1aded277ad3f310df434f5edacea20d0a31ce14a727be75",
             "PROTOCOL.md": "240493c260f35c933784ac36b6296d38cf552ee6cb725b078dcfdd0cad6945a3"}
    sources = {"magnification.csv": mag, "results/design.json": main / "design.json"}
    common = {"../v4/results/design.json", "../v4/forward/roles.csv", "../v4/forward/decisions.csv",
              "PROTOCOL.md", "contrast.py", "zoom.py", "evaluate.py"}
    expected = {k + ".csv" for k in KEYS}
    designs = []
    for folder, inputs, outputs in (
        (main, common, expected - {"mismatch.csv"} | {"folds.csv", "roles.csv"}),
        (match, common | set(sources) | {"FOLLOW_UP.md", "match.py"}, expected)):
        doc = json.loads((folder / "design.json").read_text())
        require(doc["partial"] is False and set(doc["inputs"]) == inputs, folder)
        require(set(doc["outputs"]) == outputs, folder)
        for f, h in doc["inputs"].items():
            require(h == known.get(f, h) == digest(sources.get(f, HERE / f)), f)
        for f, h in doc["outputs"].items():
            require(h == digest(folder / f), folder / f)
        designs.append(doc["features"])
    a, b = designs
    require(set(a) == {"dark", "thick", "local", "texture", "pyramid"}
            and b == dict(a, level2=b["level2"], level4=b["level4"]), "feature keys / hashes")
    return b


def roster(mag, main):
    manifest = read(E / "results/manifest.csv")
    by_path = {r["path"]: i for i, r in enumerate(manifest)}
    split = {by_path[r["path"]]: r for r in read(E / "v2/results/splits.csv") if r["scheme"] == "date"}
    rows = read(mag)
    meta = {int(r["id"]): r for r in rows}
    require(len(rows) == len(split) == 352 and split.keys() == meta.keys(), "id coverage")
    for i, r in meta.items():
        require(all(r[k] == split[i][k] for k in ("date", "path", "label"))
                and r["label"] == manifest[i]["label"], ("identity", i))
        require(abs(float(r["nm_per_px"]) - int(r["scale_nm"]) / int(r["bar_px"])) < 5.1e-10,
                ("nm/px", i))
    later = {i for i, r in meta.items() if r["date"] >= "2015-01-01"}
    films = {i for i in meta.keys() - later if meta[i]["label"] == "films"}
    porous = meta.keys() - films - later
    require((len(films), len(porous), len(later)) == (95, 50, 207), "calendar")
    sizes = Counter(meta[i]["date"] for i in films)
    rotation, counts = {}, [0, 0, 0]
    for d in sorted(sizes, key=lambda d: (-sizes[d], d)):
        c = counts.index(min(counts))
        rotation[d] = c
        counts[c] += sizes[d]
    require(counts == [35, 30, 30], "calendar balance")
    plans = []
    roles = {}
    for c in range(3):
        cal = {i for i in films if rotation[meta[i]["date"]] == c}
        plans.append((films - cal, porous, cal, later))
        for key in ("date", "group"):
            owner = {}
            for name, members in zip(("films", "porous", "cal", "test"), plans[-1], strict=True):
                for i in members:
                    require(owner.setdefault(split[i][key], name) == name, ("leak", c, key, i))
                    roles[c, i] = name, meta[i]["date"]
    for path in (E / "v4/forward/roles.csv", main / "roles.csv"):
        left = roles.copy()
        for r in read(path):
            if r["setting"] == "calendar":
                require(r["fold"] == "0" and left.pop((int(r["cal"]), int(r["id"]))) ==
                        (r["role"], r["date"]), (path, r))
        require(not left, path)
    july = {i for i in later if meta[i]["date"] == "2015-07-01"}
    flags = defaultdict(list)
    for r in read(E / "v3/results/july.csv"):
        flags[by_path[r["path"]]].append(int(r["flag"]))
    hard = {i for i in july if not any(flags[i])}
    require(set(flags) == july and len(july) == 50 and len(hard) == 11 and
            all(len(v) == 20 for v in flags.values()), "historical July cases")
    old = {int(r["id"]): (Fraction(r["rank"]), int(r["flag"]))
           for r in read(E / "v4/forward/decisions.csv")
           if (r["setting"], r["method"], r["rule"]) == ("calendar", "ratio", "p025")}
    require(old.keys() == later, "v4 comparison")
    return meta, plans, july, hard, old


def vectors(base, zoom, ids, hashes):
    with np.load(base, allow_pickle=False) as f:
        x = f["texture"]
        require(sha256(x.tobytes()).hexdigest() == "33755a14dbf8733b15511d1f0a3415f085f1082cd00fc762fb0037fe21f1b7c8",
                "source texture")
        native = x[ids].astype(np.float64)
    with np.load(zoom, allow_pickle=False) as f:
        require(str(f["source"]) == digest(HERE / "zoom.py") and np.array_equal(f["ids"], ids), "zoom IDs")
        levels = [native, f["level2"], f["level4"], f["pyramid"]]
    for name, z in zip(("texture", "level2", "level4", "pyramid"), levels, strict=True):
        require(z.shape == (352, 6208) and z.dtype == np.float64 and
                sha256(z.tobytes()).hexdigest() == hashes[name], name)
        np.testing.assert_allclose(np.sum(z*z, axis=1), 1., rtol=0, atol=1e-6 if name == "texture" else 1e-10)
    total = sum(levels[:3])
    np.testing.assert_allclose(total / np.sqrt((total**2).sum(1, keepdims=True)), levels[3],
                               rtol=0, atol=1e-12)
    return levels


def pair_cache(meta, plans, levels):
    # Compute exactly the union of allowed ordered pairs. No test-to-test distances.
    use = defaultdict(set)
    queries = {}
    for c, (films, porous, cal, later) in enumerate(plans):
        for i in cal | later | porous:
            role = "cal" if i in cal else ("positive" if i in porous else "test")
            banks = [sorted(films), sorted(j for j in porous if meta[j]["date"] != meta[i]["date"])]
            for bank in banks:
                require(len(bank) >= 5 and all(meta[j]["date"] < "2015-01-01" and
                        meta[j]["date"] != meta[i]["date"] for j in bank), ("bank", c, i))
                use[i].update(bank)
            queries[c, role, i] = banks
    idx = {i: k for k, i in enumerate(sorted(meta))}
    cache = {}
    for i, refs in use.items():
        ids = sorted(refs)
        ri = [idx[j] for j in ids]
        def euclidean(a, b):
            delta = levels[b][ri]
            delta -= levels[a][idx[i]]
            return np.sqrt(np.einsum("ij,ij->i", delta, delta))
        choices = [(0, 0), (1, 0), (0, 1), (2, 0), (0, 2)]
        costs = [euclidean(a, b) for a, b in choices]
        same = [costs[0], euclidean(3, 3), euclidean(1, 1), euclidean(2, 2)]
        for k, j in enumerate(ids):
            # Exact positive ratios avoid logarithms and floating-point half-step decisions.
            u = int(meta[i]["scale_nm"]) * int(meta[j]["bar_px"])
            v = int(meta[j]["scale_nm"]) * int(meta[i]["bar_px"])
            options = []
            for h, (a, b) in enumerate(choices):
                x, y = u << b, v << a
                options.append((Fraction(max(x, y), min(x, y)), a+b, h))
            factor, _, best = min(options)
            require((factor > 2) == (max(u, v) > 8 * min(u, v)), ("scale", i, j))
            dist = tuple(float(d[k]) for d in same) + (float(costs[best][k]), min(float(d[k]) for d in costs))
            cache[i, j] = factor, dist
            if (j, i) in cache:
                require(cache[j, i] == cache[i, j], ("asymmetry", i, j))
    repeated = sum(len(refs) for banks in queries.values() for refs in banks)
    reversible = sum((j, i) in cache for i, j in cache)
    equal = sum(factor == 2 for factor, _ in cache.values())
    above = sum(factor > 2 for factor, _ in cache.values())
    print("Legal directed pairs", len(cache), "reversible", reversible, "with repetitions", repeated)
    print("Unique pairs at 2x", equal, "strictly above 2x", above)
    return cache, queries


def quantile(xs, percent):
    k, rem = divmod((len(xs) - 1) * percent, 100)
    return ((100 - rem) * xs[k] + rem * xs[min(k+1, len(xs)-1)]) / 100


def reconstruct(meta, plans, levels, tables):
    cache, queries = pair_cache(meta, plans, levels)
    scores, combined = {}, defaultdict(list)
    for (c, role, i), banks in queries.items():
        logs = []
        for name, refs in zip(("films", "porous"), banks, strict=True):
            bad = {j for j in refs if cache[i, j][0] > 2}
            nearest = [sorted(refs, key=lambda j: (cache[i, j][1][h], j))[:5] for h in range(6)]
            logs.append([math.log(cache[i, n[-1]][1][h]) for h, n in enumerate(nearest)])
            tables["mismatch"].append(dict(cal=c, role=role, id=i, label=meta[i]["label"], bank=name,
                n=len(refs), within2=len(refs)-len(bad), beyond2=len(bad),
                min_factor=float(min(cache[i, j][0] for j in refs)),
                physical_5_bad=len(bad.intersection(nearest[4])), minimum_5_bad=len(bad.intersection(nearest[5]))))
        for h, method in enumerate(METHODS):
            s = logs[0][h] - logs[1][h]
            scores[c, method, i] = s
            tables["components"].append(dict(setting="calendar", fold=0, cal=c, method=method,
                                             role=role, id=i, score=s))
    for c, (_, porous, cal, later) in enumerate(plans):
        for method in METHODS:
            x = sorted(scores[c, method, i] for i in cal)
            q1, q3, q95 = (quantile(x, p) for p in (25, 75, 95))
            scale = max(1e-12, q3-q1)
            by_day = defaultdict(list)
            for i in porous:
                by_day[meta[i]["date"]].append(scores[c, method, i])
            require(len(by_day) == 2, "positive days")
            center = sum(quantile(sorted(v), 50) for v in by_day.values()) / 2
            cut = max(q95, (q95 + center)/2)
            tables["calibration"].append(dict(setting="calendar", fold=0, cal=c, method=method, n=len(x),
                q25=q1, q75=q3, q95=q95, iqr=scale, maximum=x[-1], source_center=center, anchor_cut=cut))
            for i in later:
                t = scores[c, method, i]
                combined[method, i].append((len(x) - bisect_left(x, t), (t-x[-1])/scale, (t-cut)/scale))
    for (method, i), values in combined.items():
        require(len(values) == 3, ("rotations", method, i))
        over, m, a = zip(*values)
        rank = Fraction(sum(over)+1, 96)
        margin, anchor = sorted(m)[1], sorted(a)[1]
        tables["decisions"].append(dict(setting="calendar", fold=0, method=method, id=i, rank=rank,
            margin=margin, anchor=anchor, rank_flag=int(rank <= Fraction(1, 40)),
            margin_flag=int(margin > 0), anchor_flag=int(anchor > 0)))


def reports(meta, july, hard, old, tables):
    pos = {i for i in old if meta[i]["label"] == "porous"}
    previous = {i for i in pos if old[i][1]}
    dates = defaultdict(set)
    for i in old:
        dates[meta[i]["date"]].add(i)
    require((len(pos), len(previous), len(dates)) == (71, 70, 8), "future counts")
    for method in METHODS:
        rows = {r["id"]: r for r in tables["decisions"] if r["method"] == method}
        require(rows.keys() == old.keys(), method)
        if method == "texture":
            require({i: (r["rank"], r["rank_flag"]) for i, r in rows.items()} == old, "v4 rank")
        for rule in ("rank", "margin", "anchor"):
            info = dict(setting="calendar", method=method, rule=rule)
            calls = {i for i, r in rows.items() if r[rule+"_flag"]}
            hits = calls & pos
            rates = []
            for d, ids in dates.items():
                label, = {meta[i]["label"] for i in ids}
                k = len(calls & ids)
                tables["days"].append(dict(**info, date=d, label=label, n=len(ids), flagged=k))
                if label == "films":
                    rates.append(k/len(ids))
            # Integrate the ROC in count space, keeping tied thresholds indivisible.
            def key(i):
                return rows[i][rule]
            order = sorted(rows, key=key, reverse=rule != "rank")
            p = n = twice_area = ceiling = 0
            for _, group in groupby(order, key):
                ids = set(group)
                dp, dn = len(pos & ids), len(ids - pos)
                twice_area += dn * (2*p + dp)
                p, n = p + dp, n + dn
                if n <= 6:
                    ceiling = p
            tp, fp = len(hits), len(calls - pos)
            tables["summary"].append(dict(**info, hard=len(hits & hard), july=len(hits & july),
                tp=tp, fp=fp, tn=n-fp, fn=p-tp, gained=len(hits-previous), lost=len(previous-hits),
                worst_fpr=max(rates), day_fpr=sum(rates)/len(rates), auc=twice_area/(2*p*n),
                ceiling=ceiling, all_days=int(max(rates)<.05), success=int(tp>=40 and fp<=6)))


def compare(name, expected, actual):
    def key(row):
        return tuple(str(row[k]) for k in KEYS[name].split())
    want = {key(r): r for r in expected}
    require(len(want) == len(expected) == len(actual), (name, "rows"))
    largest = 0.
    for row in actual:
        k = key(row)
        r = want.pop(k)
        require(row.keys() == r.keys(), (name, k, "fields"))
        for f, v in r.items():
            if isinstance(v, float):
                delta = abs(float(row[f]) - v)
                require(delta <= 1e-10, (name, k, f, v, row[f]))
                largest = max(largest, delta)
            else:
                require(row[f] == str(v), (name, k, f, v, row[f]))
    require(not want, name)
    return largest


def self_test(tables):
    for x, p, v in (([1, 2], 50, 1.5), ([1, 1, 8, 8, 8], 25, 1), ([1, 2, 3, 4], 95, 3.85)):
        require(quantile(x, p) == v, "test quantile")
    failures = 0
    for name, rows in tables.items():
        expected = rows[:2]
        a, b = ({k: str(v) for k, v in r.items()} for r in expected)
        require(compare(name, expected, [b, a]) == 0., "row ordering")
        cases = [[a], [a, a], [dict(a, extra="0"), b]]
        for k, v in expected[0].items():
            if isinstance(v, float):
                corrupt = ["nan", "inf", str(v + 1e-9)]
            elif isinstance(v, int):
                corrupt = [str(v + 1)]
            elif isinstance(v, Fraction):
                corrupt = [str(v + Fraction(1, 96))]
            else:
                corrupt = [str(v) + "_changed"]
            cases.extend([[dict(a, **{k: value}), b] for value in corrupt])
        for case in cases:
            try:
                compare(name, expected, case)
            except (KeyError, ValueError):
                failures += 1
            else:
                raise ValueError(("Accepted corruption", name, case))
    print("Self-test rejected", failures, "in-memory corruptions")


def audit(base, zoom, mag, main, match):
    hashes = load_design(main, match, mag)
    meta, plans, july, hard, old = roster(mag, main)
    levels = vectors(base, zoom, sorted(meta), hashes)
    tables = defaultdict(list)
    reconstruct(meta, plans, levels, tables)
    reports(meta, july, hard, old, tables)
    require({k: len(v) for k, v in tables.items()} ==
            dict(components=5196, calibration=18, decisions=1242, days=144, summary=18, mismatch=1732),
            "reconstruction size")
    self_test(tables)
    for name in KEYS:
        filename = name + ".csv"
        err = compare(name, tables[name], read(match / filename))
        print(f"{name}: {len(tables[name])} rows, max absolute error {err:.3g}")
        if name != "mismatch":
            ref = [r for r in read(main / filename) if r["setting"] == "calendar" and r["method"] in METHODS[:2]]
            part = [r for r in tables[name] if r["method"] in METHODS[:2]]
            control = compare(name, part, ref)
            print(f"  main controls: {len(ref)} rows, max absolute error {control:.3g}")
    print("PASS", match, "pyramid", hashes["pyramid"])


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit("check_match.py BASE.npz ZOOM.npz MAGNIFICATION.csv MAIN_DIR MATCH_DIR")
    audit(*map(Path, sys.argv[1:]))
