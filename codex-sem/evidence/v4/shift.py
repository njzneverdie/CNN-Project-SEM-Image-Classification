"""Diagnose acquisition-day structure in frozen SEM-03 representations only."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "v3/results"
METHODS = ("raw", "equalized", "percentile")


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unrecognized historical input {path.name}")
    return data.decode().splitlines()


def sources():
    design = json.loads("\n".join(checked(V3/"design.json",
        "e0e042f2f13051a748310f45bdbeeafff6c4624f180bae8fcea5185577962650")))
    manifest = list(csv.DictReader(checked(ROOT/"results/manifest.csv",
                                          design["inputs"]["manifest.csv"])))
    splits = csv.DictReader(checked(ROOT/"v2/results/splits.csv",
                                   design["inputs"]["splits.csv"]))
    # Only use the image scheme's linked-field IDs. Its fold assignments are ignored.
    fields = {r["path"]: r for r in splits if r["scheme"] == "image"}
    reps, records = [], []
    for i, row in enumerate(manifest):
        p = row["path"]
        if p in fields:
            r = fields[p]
            records.append(r)
            if row["sha256"] == r["group"]:
                reps.append((i, r))
    if (len(records) != 352 or len(reps) != 348 or
            len({(r["group"],r["label"],r["date"]) for r in records}) != 348):
        raise ValueError("Incorrect field groups")
    decisions = csv.DictReader(checked(V3/"decisions.csv",
        "a9dffc9ac3c88813cf6ffe7f302cc4b6208733d5487c92151b7e7cfe3e14fe99"))
    flags = {(r["method"],r["path"]): int(r["flag"]) for r in decisions
             if r["method"] in METHODS and r["rule"] == "median"}
    if set(flags) != set(itertools.product(METHODS,fields)):
        raise ValueError("Missing SEM-03 median predictions")
    return design["features"], records, reps, flags


def median(values):
    return float(np.median(values)) if len(values) else ""


def distances(x):
    # Avoid cancellation near zero. No centering, matching or transforms across days.
    return np.stack([np.linalg.norm(x - row, axis=1) for row in x])


def describe(x, method, label, records, reps, flags):
    group = [(i,r) for i,r in reps if r["label"] == label]
    rdates = np.array([r["date"] for _,r in group])
    ids = {d: np.flatnonzero(rdates == d) for d in sorted(set(rdates))}
    if min(map(len,ids.values())) < 2:
        raise ValueError("No within-day comparison for singleton date")
    dists = distances(x[[i for i,_ in group]].astype(np.float64))
    within = {}
    for d, ix in ids.items():
        block = dists[np.ix_(ix,ix)]
        within[d] = float(block[np.triu_indices(len(ix),1)].mean())
    pairs = []
    by_date = {d: [] for d in ids}
    for a,b in itertools.combinations(ids,2):
        cross = float(dists[np.ix_(ids[a],ids[b])].mean())
        energy = 2*cross - within[a] - within[b]
        for day in (a,b):
            by_date[day].append(energy)
        pairs.append(dict(method=method,label=label,date_a=a,date_b=b,
                          fields_a=len(ids[a]),fields_b=len(ids[b]),
                          mean_within_a=within[a],mean_within_b=within[b],
                          mean_cross=cross,energy_u=energy))
    days = []
    np.fill_diagonal(dists,np.inf)
    for day, ix in ids.items():
        cohort = [r for r in records if r["date"] == day and r["label"] == label]
        called = np.array([flags[method,group[i][1]["path"]] == 1 for i in ix])
        same = dists[np.ix_(ix,ix)].min(axis=1)
        other = dists[np.ix_(ix,rdates != day)].min(axis=1)
        if not (np.isfinite(same).all() and np.isfinite(other).all()):
            raise ValueError("No neighbor for date")
        days.append(dict(method=method,label=label,date=day,images=len(cohort),
                         image_flags=sum(flags[method,r["path"]] for r in cohort),
                         fields=len(ix),field_flags=int(called.sum()),
                         closer_same=int(sum(same<other)),tied=int(sum(same==other)),
                         same_random=(len(ix)-1)/(len(group)-1),
                         median_nn_same=median(same),median_nn_other=median(other),
                         median_other_minus_same=median(other-same),
                         flagged_closer_same=int(sum((same<other) & called)),
                         median_same_flagged=median(same[called]),
                         median_same_unflagged=median(same[~called]),
                         median_other_flagged=median(other[called]),
                         median_other_unflagged=median(other[~called]),
                         median_gap_flagged=median((other-same)[called]),
                         median_gap_unflagged=median((other-same)[~called]),
                         median_energy_u=median(by_date[day])))
    print(method,label,"same nearest",sum(r["closer_same"] for r in days),"/",len(group),
          "random",round(sum(r["same_random"]*r["fields"] for r in days)/len(group),5),
          "ties",sum(r["tied"] for r in days),
          "median_u",round(median([r["energy_u"] for r in pairs]),5),
          "positive",sum(r["energy_u"]>0 for r in pairs),"/",len(pairs))
    return pairs, days


def export(path, rows):
    with path.open("x",newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow({k:f"{v:.10f}" if isinstance(v,float) else v
                          for k,v in row.items()})


def main(cache, dest):
    expected, records, reps, flags = sources()
    pairs, days = [], []
    with np.load(cache,allow_pickle=False) as archive:
        for method in METHODS:
            x = archive[method]
            if hashlib.sha256(x.tobytes()).hexdigest() != expected[method]:
                raise ValueError(f"SEM-03 feature mismatch for {method}")
            for label in ("films","porous"):
                p,d = describe(x,method,label,records,reps,flags)
                pairs.extend(p)
                days.extend(d)
    if len(pairs)!=291 or len(days)!=54:
        raise ValueError("Unexpected day count")
    dest.mkdir(parents=True,exist_ok=False)
    export(dest/"shift_pairs.csv",pairs)
    export(dest/"shift_days.csv",days)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
