"""Audit SEM-04 from exported scores using only Python's standard library."""
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V3 = HERE.parent/"v3/results"
MANIFEST = HERE.parent/"results/manifest.csv"
SPLITS = HERE.parent/"v2/results/splits.csv"
LOCKS = {
    HERE/"PROTOCOL.md": "30e13d2a7ef6ba48ee4a1e21ee716062fc10be6f4d3a4d5dda4f8f88543d5e7c",
    MANIFEST: "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    SPLITS: "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    V3/"july.csv": "755bf0a8383d0cf59fbebaaaefce62da55d6c8d4df4ecfeee50a9d7b83e6930c",
    V3/"decisions.csv": "a9dffc9ac3c88813cf6ffe7f302cc4b6208733d5487c92151b7e7cfe3e14fe99",
    V3/"components.csv": "e01bc994ffc4f9cd41303b0612c38ac9cbeb39e33cbb8cee76a273272c90ca8a",
}
METHODS = ("raw5", "texture5", "relative", "prototype", "raw_ridge", "texture_ridge", "ratio")
RULES = {"m05": ("median",20), "m025": ("median",40), "p05": ("pooled",20),
         "p025": ("pooled",40), "p01": ("pooled",100), "u05": ("unanimous",20)}
FOLDS = range(4)


def require(ok, where):
    if not ok:
        raise ValueError(where)


def table(file, headers=None):
    with file.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        if headers:
            names = reader.fieldnames or []
            require(len(names) == len(set(names)) and set(headers.split()) == set(names),
                    f"Unexpected {file.name} columns {names}")
        for row in reader:
            require(None not in row and None not in row.values(),
                    f"Malformed {file.name} row {reader.line_num}")
            yield row


def match(row, expected, where):
    for field, value in expected.items():
        actual = row[field]
        if isinstance(value, float):
            ok = abs(float(actual)-value) <= 1e-10
        elif isinstance(value, Fraction):
            ok = Fraction(actual) == value
        else:
            ok = actual == str(value)
        require(ok, f"{where} {field} expected {value}, got {actual}")


class Study:
    def __init__(self):
        for file, expected in LOCKS.items():
            require(sha256(file.read_bytes()).hexdigest() == expected,
                    f"Changed frozen input {file.name}")
        ids = {r["path"]: i for i,r in enumerate(table(MANIFEST))}
        split = list(table(SPLITS))
        self.data = {ids[r["path"]]: r for r in split if r["scheme"] == "date"}
        self.films, self.porous = set(), set()
        self.by_day = defaultdict(set)
        fields = {ids[r["path"]]: r["group"] for r in split if r["scheme"] == "image"}
        for i,r in self.data.items():
            self.by_day[r["date"]].add(i)
            (self.films if r["label"] == "films" else self.porous).add(i)
        require((len(self.films), len(self.porous), len(self.by_day)) == (231,121,18),
                "Dated inventory")
        for group in (lambda i: fields[i], lambda i: self.data[i]["date"]):
            roles = defaultdict(set)
            for i,r in self.data.items():
                roles[group(i)].add((r["fold"],r["label"]))
            require(all(len(s) == 1 for s in roles.values()), "Group split across folds or labels")
        self.july = self.by_day["2015-07-01"]
        old = defaultdict(dict)
        for row in table(V3/"july.csv"):
            old[ids[row["path"]]][row["method"],row["rule"]] = int(row["flag"])
        self.hard = {i for i,calls in old.items() if not any(calls.values())}
        require(set(old) == self.july and len(self.july) == 50 and len(self.hard) == 11
                and all(len(calls)==20 for calls in old.values()), "Historical hard set")
        self.raw = {ids[r["path"]]: r for r in table(V3/"decisions.csv")
                    if (r["method"],r["rule"]) == ("raw","median")}
        self.baseline = {i for i,r in self.raw.items() if r["flag"] == "1"}
        require((len(self.baseline & self.films), len(self.baseline & self.porous),
                 len(self.baseline & self.july)) == (19,80,22), "SEM-03 control")
        self.distances = {(int(r["fold"]),int(r["cal_fold"]),r["role"],ids[r["path"]]):
                          float(r["score"]) for r in table(V3/"components.csv") if r["method"]=="raw"}
        self.film = {f: {i for i in self.films if int(self.data[i]["fold"]) == f} for f in FOLDS}
        self.pos = {f: {i for i in self.porous if int(self.data[i]["fold"]) == f} for f in FOLDS}


def provenance(root):
    inputs = ["results/manifest.csv","v2/results/splits.csv","v2/results/links.csv",
              "v2/results/design.json","v3/results/decisions.csv","v3/results/july.csv",
              "v4/PROTOCOL.md","v4/texture.py","v4/study.py"]
    outputs = ["banks.csv","scores.csv","decisions.csv","hard.csv","folds.csv","days.csv","summary.csv"]
    expected = {
        "inputs": {name:sha256((HERE.parent/name).read_bytes()).hexdigest() for name in inputs},
        "outputs": {name:sha256((root/name).read_bytes()).hexdigest() for name in outputs},
        "features": {
            "raw":"819ea7fc6606131411ae7e8f54ac69496d21748030795e31402222e21e936fa7",
            "texture":"33755a14dbf8733b15511d1f0a3415f085f1082cd00fc762fb0037fe21f1b7c8",
        },
    }
    require(json.loads((root/"design.json").read_text()) == expected, "Study provenance mismatch")


def references(file, study):
    expected = set()
    for o,f,c in product(FOLDS,repeat=3):
        if c != f:
            p = (f+o)%4
            films = study.films - study.film[f] - study.film[c]
            porous = study.porous - study.pos[p]
            expected.update((o,f,p,c,i,study.data[i]["label"]) for i in films | porous)
    for row in table(file,"offset film porous cal id label"):
        key = tuple(int(row[k]) for k in ("offset","film","porous","cal","id")) + (row["label"],)
        require(key in expected, f"Unexpected reference {key}")
        expected.remove(key)
    require(not expected, f"Missing {len(expected)} references")


def scores(file, study):
    batches = defaultdict(dict)
    for row in table(file, "offset film porous cal role id " + " ".join(METHODS)):
        o,f,p,c,i = (int(row[k]) for k in ("offset","film","porous","cal","id"))
        role = row["role"]
        key = o,f,c,role
        require(o in FOLDS and f in FOLDS and c in FOLDS and c != f and p == (o+f)%4
                and role in ("cal","test") and i not in batches[key], f"Score role {key} id {i}")
        values = {m: float(row[m]) for m in METHODS}
        require(all(math.isfinite(v) for v in values.values()) and
                all(values[m]>=0 for m in ("raw5","texture5","relative","ratio")),
                f"Invalid score {key} id {i}")
        if o == 0:
            match(row, {"raw5": study.distances[f,c,role,i]}, f"SEM-03 distance {key} id {i}")
        batches[key][i] = values
    for o,f,c in product(FOLDS,repeat=3):
        if f == c:
            continue
        require(set(batches[o,f,c,"cal"]) == study.film[c], f"Calibration members {o,f,c}")
        require(set(batches[o,f,c,"test"]) == study.film[f] | study.pos[(f+o)%4],
                f"Test members {o,f,c}")
    return batches


def combine(counts):
    ordered = sorted(Fraction(1+b,1+n) for b,n in counts)
    return {"median": ordered[1], "unanimous": ordered[2],
            "pooled": Fraction(1+sum(b for b,n in counts),1+sum(n for b,n in counts))}


def decisions(file, study, batches):
    pending = set(product(FOLDS,METHODS,study.data))
    ranks = {}
    flags = defaultdict(set)
    for row in table(file,"offset film porous id method median pooled unanimous " + " ".join(RULES)):
        o,f,p,i = (int(row[k]) for k in ("offset","film","porous","id"))
        m = row["method"]
        key = o,m,i
        require(key in pending and f in FOLDS and p == (f+o)%4 and
                i in (study.film[f] | study.pos[p]), f"Decision membership {key}")
        pending.remove(key)
        counts = []
        for c in FOLDS:
            if f != c:
                query = batches[o,f,c,"test"][i][m]
                cal = batches[o,f,c,"cal"]
                counts.append((sum(v[m] >= query for v in cal.values()),len(cal)))
        values = combine(counts)
        ranks[key] = values
        calls = {r: int(values[which] <= Fraction(1,den)) for r,(which,den) in RULES.items()}
        match(row, {**values,**calls}, f"Decision {key}")
        for r,flag in calls.items():
            if flag:
                flags[o,m,r].add(i)
        if (o,m) == (0,"raw5"):
            match(study.raw[i],{"rank": float(values["median"]),"flag": calls["m05"]},
                  f"SEM-03 median control id {i}")
    require(not pending, f"Missing {len(pending)} decisions")
    return ranks, flags


def hard_cases(file, study, ranks, flags):
    pending = set(product(FOLDS,METHODS,study.hard))
    header = "offset film porous id path method median pooled unanimous " + " ".join(RULES)
    for row in table(file,header):
        o,m,i = int(row["offset"]),row["method"],int(row["id"])
        key = o,m,i
        require(key in pending, f"Unexpected hard case {key}")
        pending.remove(key)
        p = int(study.data[i]["fold"])
        expected = dict(film=(p-o)%4,porous=p,path=study.data[i]["path"],**ranks[key])
        expected.update({r:int(i in flags[o,m,r]) for r in RULES})
        match(row, expected, f"Hard case {key}")
    require(not pending, f"Missing {len(pending)} hard-case rows")


def auc(pos, neg):
    """Smaller rank is more positive. Count two points for wins and one for ties."""
    return Fraction(sum(2 if a < b else int(a == b) for a in pos for b in neg),
                    2*len(pos)*len(neg))


def below(errors, count):
    return 20*errors < count


def outcomes(study, ranks, flags):
    expected = set(product(FOLDS,METHODS,RULES))
    folds, days, summaries = {}, {}, {}
    for key in sorted(expected):
        o,m,r = key
        calls = flags[key]
        tp,fp = len(calls & study.porous),len(calls & study.films)
        hard,july = len(calls & study.hard),len(calls & study.july)
        daily = []
        for date,images in study.by_day.items():
            n, flagged = len(images),len(calls & images)
            label = study.data[min(images)]["label"]
            if label == "films":
                daily.append(Fraction(flagged,n))
            days[key,date] = dict(label=label,n=n,flagged=flagged)
        overall_auc = []
        all_ok = True
        for f in FOLDS:
            p = (f+o)%4
            pos,neg = study.pos[p],study.film[f]
            a,b = len(calls & pos),len(calls & neg)
            rank = RULES[r][0]
            fold_auc = auc([ranks[o,m,i][rank] for i in pos],[ranks[o,m,i][rank] for i in neg])
            overall_auc.append(fold_auc)
            folds[key,str(f)] = dict(porous=p,tp=a,fp=b,tn=len(neg)-b,fn=len(pos)-a,
                                     auc=float(fold_auc))
            all_ok &= below(b,len(neg))
        sums = dict(hard=hard,july=july,tp=tp,fp=fp,
                    gained=len((calls-study.baseline) & study.porous),
                    lost=len((study.baseline-calls) & study.porous),
                    day_fpr=float(sum(daily)/len(daily)),worst_fpr=float(max(daily)),
                    auc=float(sum(overall_auc)/4),all_folds=int(all_ok),
                    success=int(below(fp,231) and hard>=1 and july>=22 and tp>=80))
        summaries[key] = sums
    return folds, days, summaries


def check_outcomes(root, expected):
    folds, days, summaries = expected
    for file,extra,group in (("folds.csv","film",folds.copy()),("days.csv","date",days.copy()),
                             ("summary.csv","",summaries.copy())):
        header = "offset method rule " + extra + " " + " ".join(next(iter(group.values())))
        for row in table(root/file,header):
            key = int(row["offset"]),row["method"],row["rule"]
            index = (key,row[extra]) if extra else key
            require(index in group, f"Duplicate or unexpected {file} row {index}")
            match(row, group.pop(index), f"{file} {index}")
        require(not group, f"Missing {len(group)} rows from {file}")
    return summaries


def self_test(root, study, batches, ranks, flags, expected):
    """Check boundary cases and corrupt one in-memory row per test."""
    from unittest.mock import patch
    example = combine([(0,19),(1,39),(0,39)])
    require(example == dict(median=Fraction(1,20),unanimous=Fraction(1,20),
                            pooled=Fraction(2,98)), "Rank pooling")
    require(auc([Fraction(1,20),Fraction(1,10)],[Fraction(1,10)]) == Fraction(3,4), "Tie")
    require(not below(3,60) and below(11,231) and not below(12,231), "Strict 5%")
    functions = {
        "banks.csv": lambda: references(root/"banks.csv",study),
        "scores.csv": lambda: scores(root/"scores.csv",study),
        "decisions.csv": lambda: decisions(root/"decisions.csv",study,batches),
        "hard.csv": lambda: hard_cases(root/"hard.csv",study,ranks,flags),
    }
    fields = {
        "banks.csv": {"label":"invalid"},
        "scores.csv": {"role":"ref","raw5":"0.999999","relative":"NaN","ratio":"-1"},
        "decisions.csv": {"median":"0","pooled":"0","unanimous":"0","m025":"2"},
        "hard.csv": {"path":"invalid","p025":"2"},
        "folds.csv": {"auc":"-1","fp":"-1"},
        "days.csv": {"flagged":"-1","label":"invalid"},
        "summary.csv": {"hard":"-1","day_fpr":"-1","success":"2","all_folds":"2"},
    }
    original = table
    count = 0
    for filename,changes in fields.items():
        for field in ["drop","duplicate",*changes]:
            def corrupt(file, headers=None):
                rows = original(file,headers)
                if file.name == filename:
                    first = next(rows)
                    if field == "duplicate":
                        yield first
                        yield first
                    elif field != "drop":
                        yield {**first,field:changes[field]}
                yield from rows

            with patch.object(sys.modules[__name__],"table",corrupt):
                try:
                    if filename in functions:
                        functions[filename]()
                    else:
                        check_outcomes(root,expected)
                except (KeyError,ValueError):
                    count += 1
                    continue
                raise AssertionError(f"Undetected change in {filename}: {field}")
    print("Passed rank, tie and strict-budget checks. Rejected",count,"corrupt tables.")


def main(root, test=False):
    study = Study()
    provenance(root)
    references(root/"banks.csv",study)
    batches = scores(root/"scores.csv",study)
    ranks,flags = decisions(root/"decisions.csv",study,batches)
    hard_cases(root/"hard.csv",study,ranks,flags)
    expected = outcomes(study,ranks,flags)
    sums = check_outcomes(root,expected)
    if test:
        self_test(root,study,batches,ranks,flags,expected)
    print("Verified",sum(map(len,batches.values())),"score rows,",len(ranks),
          "decision rows, 308 hard-case rows, 672 folds, 3024 daily counts,",
          len(sums),"summaries and the SEM-03 control.")
    for m,r in (("raw5","m05"),("relative","p025"),("texture_ridge","p025")):
        s = sums[0,m,r]
        print(m,r,"hard",s["hard"],"other July",s["july"]-s["hard"],"TP",s["tp"],
              "FP",s["fp"],"success",s["success"],"all folds <5%",s["all_folds"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    main(args.results,args.self_test)
