"""Extra time-order and duplicate sensitivity checks. Read FORWARD_PLAN first."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
from study import groups, inventory, METHODS, read, save, scores
from stress import ARMS, representatives


def early_late(meta):
    early={i for i,r in meta.items() if r["date"]<"2015-01-01"}
    test=np.array(sorted(set(meta)-early))
    film=sorted(i for i in early if meta[i]["label"]=="films")
    pos=np.array(sorted(early-set(film)))
    counts=Counter(meta[i]["date"] for i in film)
    buckets=[[] for _ in range(3)]
    for d in sorted(counts,key=lambda k:(-counts[k],k)):
        min(buckets,key=len).extend(i for i in film if meta[i]["date"]==d)
    if len(film)!=95 or len(pos)!=50 or len(test)!=207:
        raise ValueError("Calendar counts")
    for k,cal in enumerate(buckets):
        yield k,np.array(sorted(set(film)-set(cal))),pos,np.array(sorted(cal)),test


def reweighted(meta,f):
    for c in range(4):
        if f!=c:
            yield c,*groups(meta,f,f,c)


def run(meta,features,setting,f,rotations):
    members,components,decisions=[],[],[]
    by_method={m:[] for m in ARMS}
    held=None
    for c,neg,pos,cal,test in rotations:
        key=dict(setting=setting,fold=f,cal=c)
        g=(neg,pos,cal,test)
        if held is not None and not np.array_equal(held,test):
            raise ValueError("Inconsistent query roster")
        held=test
        if set(np.concatenate(g))!=set(meta) or sum(map(len,g))!=len(meta):
            raise ValueError("Not a partition")
        for column in ("date","group"):
            vs=[{meta[i][column] for i in part} for part in g]
            if len(set.union(*vs))!=sum(map(len,vs)):
                raise ValueError("Overlap")
        for role,ids in zip(("films","porous","cal","test"),g,strict=True):
            for i in ids:
                r=meta[i]
                members.append(dict(**key,id=i,date=r["date"],label=r["label"],role=role))
        if setting=="calendar" and max(meta[i]["date"] for i in np.r_[neg,pos,cal])>=min(
                meta[i]["date"] for i in test):
            raise ValueError("Future data in fit")
        values=scores(features,meta,neg,pos,np.r_[cal,test])
        for j,i in enumerate(np.r_[cal,test]):
            components.append(dict(**key,id=i,role="cal" if j<len(cal) else "test",
                                   **{m:values[j,METHODS.index(m)] for m in ARMS}))
        for m in ARMS:
            s=values[:,METHODS.index(m)]
            b=(s[:len(cal),None]>=s[None,len(cal):]).sum(0)
            by_method[m].append((len(cal),b))
    for m,rule in ARMS.items():
        for j,i in enumerate(held):
            counts=[(n,int(b[j])) for n,b in by_method[m]]
            if rule=="m05":
                rank=sorted(Fraction(1+b,1+n) for n,b in counts)[1]
                flag=int(20*rank<=1)
            else:
                rank=Fraction(1+sum(b for _,b in counts),1+sum(n for n,_ in counts))
                flag=int(40*rank<=1)
            decisions.append(dict(setting=setting,fold=f,method=m,rule=rule,id=i,date=meta[i]["date"],
                                  label=meta[i]["label"],rank=rank,flag=flag))
    return members,components,decisions


def main(cache,out):
    meta,features,_,july,hard,_=inventory(cache)
    _,ids,_=representatives(meta)
    reduced={i:meta[i] for i in ids}
    batches=[run(meta,features,"calendar",0,early_late(meta))]
    batches.extend(run(reduced,features,"representatives",f,reweighted(reduced,f)) for f in range(4))
    tables=[[row for z in batches for row in z[k]] for k in range(3)]
    daily,summary=[],[]
    for setting in ("calendar","representatives"):
        for method,rule in ARMS.items():
            rows=[r for r in tables[2] if r["setting"]==setting and r["method"]==method]
            flags={r["id"] for r in rows if r["flag"]}
            pos={r["id"] for r in rows if r["label"]=="porous"}
            neg={r["id"] for r in rows if r["label"]=="films"}
            if len(rows)!=len(pos)+len(neg) or not hard<=pos:
                raise ValueError("Test inventory")
            key=dict(setting=setting,method=method,rule=rule)
            summary.append(dict(**key,hard=len(flags&hard),july=len(flags&july),july_n=len(pos&july),
                                tp=len(flags&pos),n_pos=len(pos),fp=len(flags&neg),n_neg=len(neg)))
            for d in sorted({r["date"] for r in rows}):
                day=[r for r in rows if r["date"]==d]
                daily.append(dict(**key,date=d,label=day[0]["label"],flagged=sum(r["flag"] for r in day),
                                  n=len(day)))
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in zip(("roles","scores","decisions","days","summary"),tables+[daily,summary],strict=True):
        save(out/(name+".csv"),rows)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
