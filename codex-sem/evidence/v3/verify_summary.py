"""Check aggregate results, the named subset, bank provenance and rotation cutoffs."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import csv
import hashlib
import json
import sys

from verify import check, near, sources, METHODS, RULES, HERE


def read(file):
    with file.open() as fp:
        return list(csv.DictReader(fp))


def summary(root):
    split,_,_,_ = sources()
    files = [HERE / name for name in ["compare.py","features.py","PROTOCOL.md"]]
    files.extend([HERE.parent/"v2/results/splits.csv", HERE.parent/"results/manifest.csv"])
    design = json.loads((root/"design.json").read_text())
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    check(design["inputs"]=={p.name:digest(p) for p in files},"Changed inputs")
    check(design["banks"]==digest(root/"banks.csv"),"Changed banks")
    decisions = read(root/"decisions.csv")
    jul = [r for r in decisions if split[r["path"]]["date"]=="2015-07-01"]
    check(len(jul)==1000 and sorted(jul,key=str)==sorted(read(root/"july.csv"),key=str),"July list")
    hits = defaultdict(set)
    for r in jul:
        if int(r["flag"]):
            hits[r["path"]].add((r["method"], r["rule"]))
    print("July images missed by all 20 strategies:",50-len(hits))
    print("First persistent miss:",min({r["path"] for r in jul}-hits.keys(),default="none"))
    print("Both global median variants (raw and percentile):",
          sum({("raw","median"),("percentile","median")}<=v for v in hits.values()))
    print("Earlier failure flags:",sorted(hits.get(
        "Porous_Sponge/L0_1033c2ad9d3c6cea920a488a14b06a9b.jpg",set())))
    calls = defaultdict(dict)
    daily = defaultdict(list)
    for r in decisions:
        m,k,p = r["method"],r["rule"],r["path"]
        calls[m,k][p] = int(r["flag"])
        daily[m,k,split[p]["date"]].append(int(r["flag"]))
    for r in read(root/"dates.csv"):
        xs = daily.pop((r["method"],r["rule"],r["date"]))
        check({(v["fold"],v["label"]) for v in split.values() if v["date"]==r["date"]}==
              {(r["fold"],r["label"])},"Wrong day metadata")
        check((len(xs),sum(xs))==(int(r["n"]),int(r["flagged"])),"Day count")
    check(not daily,"Missing dates")
    old = calls["raw","single"]
    film = {p for p in split if split[p]["label"]=="films"}
    subject = {r["path"] for r in jul}
    other = set(split)-film-subject
    paired = {p for p in film if split[p]["fold"]=="3"}
    folds = read(root/"folds.csv")
    pending = {(m,k) for m in METHODS for k in RULES}
    for r in read(root/"summary.csv"):
        key = (r["method"],r["rule"])
        pending.remove(key)
        a = calls[key]
        primary = sum(a[p] for p in subject)
        alarms = sum(a[p] for p in paired)
        fp = sum(a[p] for p in film)
        tp = sum(a.values())-fp
        counts = dict(tp=tp,fp=fp,tn=231-fp,fn=121-tp,july_tp=primary,paired_fp=alarms,
                      other_lost=sum(old[p]>a[p] for p in other),
                      other_gained=sum(old[p]<a[p] for p in other),pooled_5pct=int(20*fp<=231),
                      useful=int(primary>0 and alarms<=2 and tp>=61 and fp<=23))
        check(all(int(r[k])==v for k,v in counts.items()),f"Counts {key}")
        day_rates = [mean(a[p] for p in film if split[p]["date"]==day)
                     for day in {split[p]["date"] for p in film}]
        near(r["day_fpr"],mean(day_rates),"day FPR")
        f = {x["fold"]:x for x in folds if (x["method"],x["rule"])==key}
        near(r["auc"],mean(float(x["auc"]) for x in f.values()),"AUROC")
        near(r["july_auc"],f["3"]["auc"],"July AUROC")
        near(r["july_roc_max"],50*float(f["3"]["recall_at_5"]),"July ROC limit")
    check(not pending,"Missing method or rule")
    groups = defaultdict(list)
    for r in read(root/"components.csv"):
        groups[r["method"],r["fold"],r["cal_fold"]].append(r)
    for r in read(root/"rotations.csv"):
        block = groups.pop((r["method"],r["fold"],r["cal_fold"]))
        cal = [x for x in block if x["role"]=="cal"]
        n = len(cal)
        cutoff = sorted(float(x["score"]) for x in cal)[-((n+1)//20)]
        near(r["cutoff"],cutoff,"Rotation cutoff")
        check(n==int(r["n_cal"]) and len({split[x["path"]]["date"] for x in cal})==
              int(r["cal_days"]),"Calibration day count")
        flags = Counter(split[x["path"]]["label"] for x in block
                        if x["role"]=="test" and float(x["score"])>cutoff)
        check(int(r["tp"])==flags["porous"] and int(r["fp"])==flags["films"],"Rotation counts")
    check(not groups,"Missing rotation")
    print("Passed summary, July subset, day counts, rotation thresholds and input digests.")


if __name__=="__main__":
    summary(Path(sys.argv[1]))
