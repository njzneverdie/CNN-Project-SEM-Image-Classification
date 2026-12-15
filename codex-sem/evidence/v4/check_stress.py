"""Reconstruct the four SEM-04 stress tables without importing study.py or stress.py."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median

# check_scores limits BLAS to one thread before importing NumPy.
from check_scores import LINKS, MANIFEST, inputs, pair_distances, ridge
from verify import Study, match, provenance, require, table
import numpy as np

HERE = Path(__file__).resolve().parent
RULES = {"raw5":"m05", "relative":"p025", "texture_ridge":"p025", "ratio":"p025"}
SOURCES = {
    "STRESS_PLAN.md":"3f53dba7218573c72375bcf8c0a0a33e75feae9ac334c75db29df9609048bb5d",
    "STRESS_ADDENDUM.md":"99047653714c7c3415734a79300207efeb304359595609d4bcec653fe12a1ea9",
    "stress.py":"5b80ed085447995f9ba15b6b1f05e6eb234f38a68b0c95228b839a4646588771",
}


def fields(manifest, study):
    # Walk the full graph before deciding whether an undated field is eligible.
    graph = defaultdict(set)
    for r in table(LINKS):
        i,j = int(r["i"]),int(r["j"])
        graph[i].add(j)
        graph[j].add(i)
    unseen = set(range(len(manifest)))
    dated, undated, excluded = set(),set(),set()
    while unseen:
        stack = [min(unseen)]
        group = set()
        while stack:
            i = stack.pop()
            if i not in group:
                group.add(i)
                stack.extend(graph[i])
        unseen -= group
        known = group.intersection(study.data)
        require(len({manifest[j]["label"] for j in group}) == 1, "Field crosses classes")
        if known:
            excluded |= group - known
        rep = min(known or group,key=lambda i:manifest[i]["sha256"])
        (dated if known else undated).add(rep)
    require(excluded == {276} and len(dated) == 348 and len(undated) == 117, "Field groups")
    require(Counter(manifest[i]["label"] for i in undated) == {"films":71,"porous":46},
            "Undated class counts")
    return dated,undated


def clustering(study, representatives, distances):
    rows = {}
    for feature,d in distances.items():
        for label,group in [("films",study.films),("porous",study.porous)]:
            ids = sorted(representatives & group)
            same,other = [],[]
            for i in ids:
                date = study.data[i]["date"]
                same.append(min(d[i,j] for j in ids if j!=i and study.data[j]["date"]==date))
                other.append(min(d[i,j] for j in ids if study.data[j]["date"]!=date))
            rows[feature,label] = dict(n=len(ids),same_day=sum(int(a<b) for a,b in zip(same,other)),
                                       ties=sum(int(a==b) for a,b in zip(same,other)),
                                       median_same=float(median(same)),median_other=float(median(other)))
    return rows


def reconstruct(study, texture, distances, unknown):
    """Return ranks and flags for original test queries and all eligible undated fields."""
    cal_orig = {(int(r["film"]),int(r["cal"]),int(r["id"])):r
                for r in table(HERE/"results/scores.csv")
                if r["offset"]=="0" and r["role"]=="cal"}
    decisions = {}
    dr,dt = distances["raw"],distances["texture"]
    for f in range(4):
        test = sorted(study.film[f] | study.pos[f] | unknown)
        parts = defaultdict(list)
        for c in range(4):
            if c == f:
                continue
            films = sorted(study.films - study.film[f] - study.film[c])
            porous = sorted(study.porous - study.pos[f])
            cal = sorted(study.film[c])
            query = cal + test
            w = []
            for bank in (films,porous):
                counts = Counter(study.data[i]["date"] for i in bank)
                w.extend(0.5/len(counts)/counts[study.data[i]["date"]] for i in bank)
            y = np.repeat([-1.,1.],[len(films),len(porous)])
            linear = ridge(texture,films+porous,y,np.array(w),query)
            scale = {i:sorted(dt[i,j] for j in films
                              if study.data[i]["date"] != study.data[j]["date"])[4] for i in films}
            values = {}
            for j,i in enumerate(query):
                near = sorted((dt[i,k],k) for k in films)[:5]
                dist = near[-1][0]
                denom = median(scale[k] for _,k in near)
                values[i] = dict(raw5=sorted(dr[i,k] for k in films)[4],
                                 relative=dist/max(1e-12,denom),
                                 texture_ridge=linear[j],
                                 ratio=dist/max(1e-12,sorted(dt[i,k] for k in porous)[4]))
            for m in RULES:
                for i in cal:
                    require(abs(float(cal_orig[f,c,i][m])-values[i][m]) <= 1e-9,
                            f"Changed calibration {f,c,i,m}")
                for i in test:
                    parts[m,i].append((sum(int(values[k][m]>=values[i][m]) for k in cal),len(cal)))
        for (m,i),triples in parts.items():
            require(len(triples)==3, "Incomplete rotation")
            if m=="raw5":
                rank = median(Fraction(b+1,n+1) for b,n in triples)
                flag = rank<=Fraction(1,20)
            else:
                rank = Fraction(1+sum(b for b,n in triples),1+sum(n for b,n in triples))
                flag = rank<=Fraction(1,40)
            decisions[str(f),str(i),m] = dict(rule=RULES[m],rank=rank,flag=int(flag))
    require(len(decisions)==4*(352+4*117), "Query count")
    return decisions


def targets(manifest, study, dated, undated, decisions):
    cases, by_class, dated_counts = {},{},{}
    for m,rule in RULES.items():
        for label in ("films","porous"):
            group = {i for i in undated if manifest[i]["label"]==label}
            hits = [set() for _ in range(4)]
            for i in group:
                for f in range(4):
                    key = str(f),str(i),m
                    cases[key] = dict(path=manifest[i]["path"],label=label,**decisions[key])
                    if decisions[key]["flag"]:
                        hits[f].add(i)
            by_class[m,label] = dict(rule=rule,n=len(group),any=len(set.union(*hits)),
                                     every=len(set.intersection(*hits)),
                                     **{f"fold{f}":len(h) for f,h in enumerate(hits)})
        new = {i for i,row in study.data.items() if decisions[row["fold"],str(i),m]["flag"]}
        groups = {"films":study.films, "other_dates":study.porous-study.july,
                  "other_july":study.july-study.hard, "hard":study.hard}
        for unit,ids in [("all",set(study.data)),("representatives",dated)]:
            for part,members in groups.items():
                g = ids & members
                dated_counts[m,unit,part] = dict(rule=rule,n=len(g),flagged=len(g & new),
                                                 new=len(g & (new-study.baseline)),
                                                 removed=len(g & (study.baseline-new)))
    return cases,by_class,dated_counts


def compare(root, name, keys, expected):
    columns = keys+" "+" ".join(next(iter(expected.values())))
    pending = set(expected)
    for row in table(root/name,columns):
        k = tuple(row[field] for field in keys.split())
        require(k in pending, f"Unexpected {name} row {k}")
        pending.remove(k)
        match(row,expected[k],f"{name} {k}")
    require(not pending, f"Missing {len(pending)} {name} rows")
    print(name, len(expected), "rows passed")


def main(cache, root):
    for name,digest in SOURCES.items():
        require(sha256((HERE/name).read_bytes()).hexdigest()==digest,f"Changed {name}")
    study = Study()
    provenance(HERE/"results")
    raw,texture = inputs(cache)
    manifest = list(table(MANIFEST))
    dated,undated = fields(manifest,study)
    ids = sorted(set(study.data)|undated)
    distances = {m:pair_distances(x,ids) for m,x in [("raw",raw),("texture",texture)]}
    compare(root,"clustering.csv","features label",clustering(study,dated,distances))
    decisions = reconstruct(study,texture,distances,undated)
    cases,summary,counts = targets(manifest,study,dated,undated,decisions)
    compare(root,"undated.csv","fold id method",cases)
    compare(root,"undated_counts.csv","method label",summary)
    compare(root,"dated_counts.csv","method unit part",counts)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("stress",type=Path)
    args = parser.parse_args()
    main(args.cache,args.stress)
