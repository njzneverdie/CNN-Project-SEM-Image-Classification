"""SEM-03 cross-calibration study. Inputs come only from the original date folds."""
import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "v2"
METHODS = ("raw", "equalized", "percentile", "local_low", "local_high")
RULES = ("single", "pooled", "balanced", "median")
FOLDS = range(4)
TARGET = "2015-07-01"


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return list(csv.DictReader(p.read_text().splitlines()))


def write(p, rows):
    with p.open("x", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def inventory(cache):
    manifest = HERE.parent/"results/manifest.csv"
    split = V2/"results/splits.csv"
    if digest(split) != "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce":
        raise ValueError("Date folds changed")
    if (str(cache["source"]) != digest(HERE/"features.py")
            or str(cache["manifest"]) != digest(manifest)
            or str(cache["weights"]) != "9617109a16463f250180008f9818336b767bdf5164315e8cd5761a8c34caa62a"):
        raise ValueError("Unexpected feature cache")
    idx = {r["path"]:i for i,r in enumerate(read(manifest))}
    rows = [r for r in read(split) if r["scheme"] == "date"]
    for r in rows:
        r["fold"] = int(r["fold"])
        r["id"] = idx[r["path"]]
    return rows


def schedule(rows):
    banks, batches = [], []
    for f in FOLDS:
        test = [r for r in rows if r["fold"] == f]
        for offset in (1,2,3):
            c = (f + offset) % 4
            cal = [r for r in rows if r["fold"] == c and r["label"] == "films"]
            bank = [r for r in rows if r["fold"] not in (f,c) and r["label"] == "films"]
            sets = [{r["date"] for r in part} for part in (test,cal,bank)]
            if len(set.union(*sets)) != sum(map(len,sets)):
                raise ValueError("Cross-role date overlap")
            banks.extend(dict(fold=f,cal_fold=c,path=r["path"]) for r in bank)
            batches.append((f,c,bank,cal,test))
    return banks,batches


def score(query, bank):
    # Only source bank vectors on the right. No ranking against other test images.
    q = query.reshape(-1,query.shape[-1]).astype(np.float64)
    b = bank.reshape(-1,bank.shape[-1]).astype(np.float64)
    d2 = (q*q).sum(1)[:,None] + (b*b).sum(1) - 2*(q @ b.T)
    if query.ndim == 2:
        d = np.partition(d2,4,axis=1)[:,4]
    else:
        d = d2.min(1).reshape(len(query),8).max(1)
    return np.sqrt(d.clip(min=0))


def component_scores(cache, batches):
    components, rotations = [], {}
    for method in METHODS:
        x = cache[method]
        if not np.isfinite(x).all():
            raise ValueError(method)
        for f,c,bank,cal,test in batches:
            reference = x[[r["id"] for r in bank]]
            values = {}
            for role, group in [("cal",cal),("test",test)]:
                scores = score(x[[r["id"] for r in group]],reference)
                components.extend(dict(method=method,fold=f,cal_fold=c,role=role,
                                       path=r["path"],score=s)
                                  for r,s in zip(group,scores,strict=True))
                values[role] = scores
            v,s = values["cal"],values["test"]
            days = np.array([r["date"] for r in cal])
            comparisons = v[:,None] >= s[None,:]
            by_day = [(comparisons[days==d].sum(0),int((days==d).sum())) for d in np.unique(days)]
            rotations[method,f,c] = dict(score=s,n=len(v),b=comparisons.sum(0),by_day=by_day,
                                         cutoff=np.sort(v)[-((len(v)+1)//20)])
        print("Scored",method,flush=True)
    return components,rotations


def combine(parts,i):
    # Rational arithmetic keeps mathematically tied aggregate ranks tied.
    individual = [Fraction(1+int(r["b"][i]),1+r["n"]) for r in parts]
    total = sum(r["n"] for r in parts)
    daily = [Fraction(int(counts[i]),n) for r in parts for counts,n in r["by_day"]]
    return {
        "single": individual[0],
        "pooled": Fraction(1+sum(int(r["b"][i]) for r in parts),total+1),
        "balanced": (1 + total*sum(daily)/len(daily))/(total+1),
        "median": sorted(individual)[1],
    }


def metrics(y, score, flag):
    gap = score[y,None] - score[~y]
    auc = np.mean((gap>0)+0.5*(gap==0))
    limit = np.sort(score[~y])[::-1][len(score[~y])//20]
    return dict(auc=auc,recall_at_5=float((score[y]>limit).mean()),tp=int(flag[y].sum()),
                fp=int(flag[~y].sum()),tn=int((~flag[~y]).sum()),fn=int((~flag[y]).sum()))


def evaluate(rows, rotations):
    decisions,folds,dates,rot_table = [],[],[],[]
    for method in METHODS:
        for f in FOLDS:
            test = [r for r in rows if r["fold"]==f]
            y = np.array([r["label"]=="porous" for r in test])
            days = np.array([r["date"] for r in test])
            order = [(f+i)%4 for i in (1,2,3)]
            parts = [rotations[method,f,c] for c in order]
            for c,r in zip(order,parts):
                calls = r["score"]>r["cutoff"]
                rot_table.append(dict(method=method,fold=f,cal_fold=c,cal_days=len(r["by_day"]),
                    n_cal=r["n"],cutoff=r["cutoff"],tp=int(calls[y].sum()),fp=int(calls[~y].sum())))
            ranks = [combine(parts,i) for i in range(len(test))]
            for rule in RULES:
                key = dict(method=method,fold=f,rule=rule)
                flag = np.array([20*r[rule]<=1 for r in ranks])
                rank = np.array([float(r[rule]) for r in ranks])
                score_for_auc = parts[0]["score"] if rule=="single" else -rank
                decisions.extend(dict(**key,path=r["path"],rank=rank[i],flag=int(flag[i]))
                                 for i,r in enumerate(test))
                folds.append(dict(**key,**metrics(y,score_for_auc,flag)))
                for d in np.unique(days):
                    subset = days==d
                    label, = {r["label"] for r in test if r["date"]==d}
                    dates.append(dict(**key,date=d,label=label,n=int(subset.sum()),
                                      flagged=int(flag[subset].sum())))
    return decisions,folds,dates,rot_table


def summarize(rows, decisions, folds, dates):
    baseline = {r["path"]:r["flag"] for r in decisions if r["method"]=="raw" and r["rule"]=="single"}
    other = {r["path"] for r in rows if r["label"]=="porous" and r["date"]!=TARGET}
    target = {r["path"] for r in rows if r["date"]==TARGET}
    if len(target)!=50 or len(other)!=71 or any(baseline[p] for p in target):
        raise ValueError("Historical controls failed")
    report, july = [],[]
    for method in METHODS:
        for rule in RULES:
            def select(table):
                return [r for r in table if r["method"]==method and r["rule"]==rule]
            held = select(folds)
            by_date = [r for r in select(dates) if r["label"]=="films"]
            total = {k:sum(r[k] for r in held) for k in ("tp","fp","tn","fn")}
            j, = [r for r in held if r["fold"]==3]
            calls = {r["path"]:r for r in select(decisions)}
            if len(calls)!=352 or len(by_date)!=14 or j["tp"]+j["fn"]!=50 or j["fp"]+j["tn"]!=57:
                raise ValueError("Incomplete held-out cohort")
            report.append(dict(method=method,rule=rule,july_tp=j["tp"],paired_fp=j["fp"],
                july_roc_max=round(j["recall_at_5"]*50),july_auc=j["auc"],**total,
                other_gained=sum(calls[p]["flag"] and not baseline[p] for p in other),
                other_lost=sum(baseline[p] and not calls[p]["flag"] for p in other),
                auc=np.mean([r["auc"] for r in held]),day_fpr=np.mean([r["flagged"]/r["n"] for r in by_date]),
                useful=int(j["tp"]>0 and j["fp"]<=2 and total["tp"]>=61 and total["fp"]<=23),
                pooled_5pct=int(total["fp"]<=11)))
            july.extend(calls[p] for p in sorted(target))
    return report,july


def main(cache_path, out):
    with np.load(cache_path,allow_pickle=False) as inp:
        cache = dict(inp)
    rows = inventory(cache)
    banks,batches = schedule(rows)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"banks.csv",banks)
    files = [HERE/"PROTOCOL.md", HERE/"features.py", HERE/"compare.py", V2/"results/splits.csv",
             HERE.parent/"results/manifest.csv"]
    lock = dict(inputs={p.name:digest(p) for p in files},banks=digest(out/"banks.csv"),
                features={m:sha256(cache[m].tobytes()).hexdigest() for m in METHODS})
    (out/"design.json").write_text(json.dumps(lock,indent=2,sort_keys=True)+"\n")
    comp,rot = component_scores(cache,batches)
    write(out/"components.csv",comp)
    decisions,folds,dates,rot_table = evaluate(rows,rot)
    report,july = summarize(rows,decisions,folds,dates)
    for name, data in [("decisions",decisions),("folds",folds),("dates",dates),
                       ("rotations",rot_table),("summary",report),("july",july)]:
        write(out/(name+".csv"),data)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
