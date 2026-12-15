"""SEM-04 fixed date rotations. No target fitting or score-based selection."""
import csv
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
METHODS=("raw5","texture5","relative","prototype","raw_ridge","texture_ridge","ratio")
RULES={"m05":("median",20),"m025":("median",40),"p05":("pooled",20),
       "p025":("pooled",40),"p01":("pooled",100),"u05":("unanimous",20)}
FILES=["results/manifest.csv","v2/results/splits.csv","v2/results/links.csv","v2/results/design.json",
       "v3/results/decisions.csv","v3/results/july.csv","v4/PROTOCOL.md","v4/texture.py","v4/study.py"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    with (ROOT/path).open() as fp:
        return list(csv.DictReader(fp))


def save(path,rows):
    with path.open("x",newline="") as fp:
        out=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def inventory(cache):
    old=json.loads((ROOT/"v2/results/design.json").read_text())
    inputs={s:digest(ROOT/s) for s in FILES}
    for s in FILES[:3]:
        if inputs[s]!=old["sha256"][Path(s).name]:
            raise ValueError(s)
    with np.load(cache,allow_pickle=False) as z:
        hashes={k:sha256(z[k].tobytes()).hexdigest() for k in ("raw","texture")}
        if (str(z["extractor"])!=inputs["v4/texture.py"] or hashes["raw"]!=old["features"]["global_high"]
                or hashes["texture"]!="33755a14dbf8733b15511d1f0a3415f085f1082cd00fc762fb0037fe21f1b7c8"):
            raise ValueError("Unexpected frozen feature arrays or extractor")
        arrays={k:z[k].astype(float) for k in hashes}
    ids={r["path"]:i for i,r in enumerate(read(FILES[0]))}
    meta={ids[r["path"]]:r for r in read(FILES[1]) if r["scheme"]=="date"}
    july={i for i,r in meta.items() if r["date"]=="2015-07-01"}
    hard=july-{ids[r["path"]] for r in read(FILES[5]) if int(r["flag"])}
    oldcalls={ids[r["path"]]:int(r["flag"]) for r in read(FILES[4])
              if r["method"]=="raw" and r["rule"]=="median"}
    if len(meta)!=352 or len(july)!=50 or len(hard)!=11 or set(oldcalls)!=set(meta):
        raise ValueError("SEM-03 inventory mismatch")
    return meta,arrays,dict(inputs=inputs,features=hashes),july,hard,oldcalls


def groups(meta,f,p,c):
    parts={k:[] for k in ("films","porous","cal","test")}
    seen={}
    for i,r in sorted(meta.items()):
        label=r["label"]
        j=int(r["fold"])
        if j==(f if label=="films" else p):
            role="test"
        elif label=="films" and j==c:
            role="cal"
        else:
            role=label
        parts[role].append(i)
        for v in (r["group"],r["date"]):
            if seen.setdefault(v,role)!=role:
                raise ValueError("Date or linked field crosses roles")
    return [np.array(v) for v in parts.values()]


def distances(x,y):
    squared=(x*x).sum(1)[:,None]+(y*y).sum(1)-2*(x@y.T)
    return np.sqrt(np.maximum(squared,0))


def fifth(d):
    return np.partition(d,4,axis=1)[:,4]


def day_weight(days):
    _,inv,counts=np.unique(days,return_inverse=True,return_counts=True)
    return 1.0/(len(counts)*counts[inv])


def ridge(x,f,p,q,w):
    train=x[np.r_[f,p]]
    center=w@train
    root=np.sqrt(w)
    y=np.r_[-np.ones(len(f)),np.ones(len(p))]
    bias=w@y
    a=(train-center)*root[:,None]
    dual=np.linalg.solve(a@a.T+0.001*np.eye(len(w)),root*(y-bias))
    return (x[q]-center)@(a.T@dual)+bias


def scores(features,meta,f,p,q):
    x,t=features["raw"],features["texture"]
    fd=np.array([meta[i]["date"] for i in f])
    pd=np.array([meta[i]["date"] for i in p])
    wf,wp=day_weight(fd),day_weight(pd)
    w=np.r_[wf,wp]*0.5
    raw=fifth(distances(x[q],x[f]))
    df=distances(t[q],t[f])
    dq=fifth(df)
    within=distances(t[f],t[f])
    within[fd[:,None]==fd]=np.inf
    scales=fifth(within)
    if not np.isfinite(scales).all():
        raise ValueError("Insufficient cross-day bank")
    local=np.median(scales[np.argsort(df,axis=1,kind="stable")[:,:5]],axis=1)
    relative=dq/np.maximum(local,1e-12)
    prototype=((t[q]-wf@t[f])**2).sum(1)-((t[q]-wp@t[p])**2).sum(1)
    ratio=dq/np.maximum(fifth(distances(t[q],t[p])),1e-12)
    result=np.stack([raw,dq,relative,prototype,ridge(x,f,p,q,w),ridge(t,f,p,q,w),ratio],axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite score")
    return result


def experiment(meta,features):
    banks,components,decisions=[],[],[]
    for offset in range(4):
        for film in range(4):
            porous=(film+offset)%4
            key=dict(offset=offset,film=film,porous=porous)
            counts=[]
            for cal in range(4):
                if film==cal:
                    continue
                fk,pk,c,t=groups(meta,film,porous,cal)
                for i in np.r_[fk,pk]:
                    banks.append(dict(**key,cal=cal,id=i,label=meta[i]["label"]))
                values=scores(features,meta,fk,pk,np.r_[c,t])
                for j,i in enumerate(np.r_[c,t]):
                    components.append(dict(**key,cal=cal,role="cal" if j<len(c) else "test",
                                           id=i,**dict(zip(METHODS,values[j],strict=True))))
                over=(values[:len(c),None,:]>=values[None,len(c):,:]).sum(0)
                counts.append((over,len(c)))
            for j,i in enumerate(t):
                for k,m in enumerate(METHODS):
                    parts=[(int(b[j,k]),n) for b,n in counts]
                    ranks=sorted(Fraction(1+b,1+n) for b,n in parts)
                    pooled=Fraction(1+sum(b for b,_ in parts),1+sum(n for _,n in parts))
                    combined=dict(median=ranks[1],pooled=pooled,unanimous=ranks[2])
                    flags={rule:int(combined[name]*d<=1) for rule,(name,d) in RULES.items()}
                    decisions.append(dict(**key,id=i,method=m,**combined,**flags))
    return banks,components,decisions


def summarize(meta,decisions,july,hard,old):
    summary,folds,days=[],[],[]
    films={i for i in meta if meta[i]["label"]=="films"}
    porous=set(meta)-films
    for offset in range(4):
        for method in METHODS:
            rows={r["id"]:r for r in decisions if r["offset"]==offset and r["method"]==method}
            for rule,(column,_) in RULES.items():
                key=dict(offset=offset,method=method,rule=rule)
                flagged={i for i in rows if rows[i][rule]}
                if (offset,method,rule)==(0,"raw5","m05") and flagged!={i for i,v in old.items() if v}:
                    raise ValueError("SEM-03 mismatch")
                rates=[]
                for date in sorted({r["date"] for r in meta.values()}):
                    group={i for i,r in meta.items() if r["date"]==date}
                    label,={meta[i]["label"] for i in group}
                    hits=len(group&flagged)
                    days.append(dict(**key,date=date,label=label,n=len(group),flagged=hits))
                    if label=="films":
                        rates.append(hits/len(group))
                au=[]
                below=[]
                for f in range(4):
                    g={i for i in rows if rows[i]["film"]==f}
                    pos,neg=sorted(g&porous),sorted(g&films)
                    tp,fp=len(g&porous&flagged),len(g&films&flagged)
                    a,b=([rows[i][column] for i in z] for z in (pos,neg))
                    auc=sum((x<y)+0.5*(x==y) for x in a for y in b)/(len(a)*len(b))
                    au.append(auc)
                    below.append(fp*20<len(neg))
                    folds.append(dict(**key,film=f,porous=(f+offset)%4,tp=tp,fp=fp,
                                      tn=len(neg)-fp,fn=len(pos)-tp,auc=auc))
                tp,fp=len(flagged&porous),len(flagged&films)
                h,j=len(flagged&hard),len(flagged&july)
                summary.append(dict(**key,hard=h,july=j,tp=tp,fp=fp,
                    gained=sum(not old[i] for i in porous&flagged),lost=sum(old[i] for i in porous-flagged),
                    day_fpr=mean(rates),worst_fpr=max(rates),auc=mean(au),all_folds=int(all(below)),
                    success=int(fp<=11 and h>0 and j>=22 and tp>=80)))
    return summary,folds,days


def main(cache,out):
    meta,x,record,july,hard,old=inventory(cache)
    out.mkdir(parents=True,exist_ok=False)
    banks,components,decisions=experiment(meta,x)
    save(out/"banks.csv",banks)
    save(out/"scores.csv",components)
    save(out/"decisions.csv",decisions)
    selected=[]
    for r in decisions:
        if r["id"] in hard:
            item=dict(**{s:r[s] for s in ["offset","film","porous","id"]},path=meta[r["id"]]["path"])
            item.update(r)
            selected.append(item)
    save(out/"hard.csv",selected)
    for name,table in zip(("summary","folds","days"),summarize(meta,decisions,july,hard,old),strict=True):
        save(out/(name+".csv"),table)
    record["outputs"]={file.name:digest(file) for file in sorted(out.glob("*.csv"))}
    (out/"design.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print("Completed",out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
