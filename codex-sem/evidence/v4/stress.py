"""Separate checks on residual date structure, field weighting and undated inputs."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
from study import inventory,read,save,groups,scores,distances,METHODS

ARMS={"raw5":"m05","relative":"p025","texture_ridge":"p025","ratio":"p025"}


def representatives(meta):
    manifest=read("results/manifest.csv")
    ids={r["path"]:i for i,r in enumerate(manifest)}
    reps=sorted(ids[r["path"]] for r in read("v2/results/splits.csv") if r["scheme"]=="image"
                and manifest[ids[r["path"]]]["sha256"]==r["group"])
    connected=[{i} for i in range(len(manifest))]
    for r in read("v2/results/links.csv"):
        joined=connected[int(r["i"])]|connected[int(r["j"])]
        for i in joined:
            connected[i]=joined
    unseen=sorted({min(group,key=lambda i:manifest[i]["sha256"]) for group in connected
                   if not (set(meta)&group)})
    if len(reps)!=348 or len(unseen)!=117 or 276 in unseen or sum(
            manifest[i]["label"]=="films" for i in unseen)!=71:
        raise ValueError("Unexpected field identities")
    return manifest,reps,np.array(unseen)


def date_structure(meta,x,reps):
    rows=[]
    for name,arr in x.items():
        for label in ("films","porous"):
            ids=np.array([i for i in reps if meta[i]["label"]==label])
            dates=np.array([meta[i]["date"] for i in ids])
            d=distances(arr[ids],arr[ids])
            np.fill_diagonal(d,np.inf)
            same=dates[:,None]==dates[None,:]
            a,b=(np.where(mask,d,np.inf).min(axis=1) for mask in (same,~same))
            rows.append(dict(features=name,label=label,n=len(ids),same_day=int((a<b).sum()),
                             ties=int((a==b).sum()),median_same=np.median(a),median_other=np.median(b)))
    return rows


def dated_counts(meta,reps,july,hard):
    baseline={r["path"] for r in read("v3/results/decisions.csv") if
              (r["method"],r["rule"],r["flag"])==("raw","median","1")}
    rows=[]
    for m,rule in ARMS.items():
        data={int(r["id"]):r for r in read("v4/results/decisions.csv")
              if r["offset"]=="0" and r["method"]==m}
        for label,ids in [("all",set(meta)),("representatives",set(reps))]:
            flagged={i for i in ids if int(data[i][rule])}
            pos={i for i in ids if meta[i]["label"]=="porous"}
            for part,g in [("hard",hard),("other_july",july-hard),
                           ("other_dates",pos-july),("films",ids-pos)]:
                group=ids&g
                old={i for i in group if meta[i]["path"] in baseline}
                rows.append(dict(method=m,rule=rule,unit=label,part=part,n=len(group),
                                 flagged=len(group&flagged),new=len((group&flagged)-old),
                                 removed=len(old-flagged)))
    return rows


def undated(meta,x,manifest,unseen):
    # Recompute each bank and retain only the four fixed arms.
    lookup=defaultdict(dict)
    for r in read("v4/results/scores.csv"):
        if r["offset"]=="0" and r["role"]=="cal":
            lookup[int(r["film"]),int(r["cal"])][int(r["id"])]=r
    decisions=[]
    for f in range(4):
        parts=defaultdict(list)
        for c in sorted(set(range(4))-{f}):
            film,porous,cal,_=groups(meta,f,f,c)
            z=scores(x,meta,film,porous,np.r_[cal,unseen])
            for m in ARMS:
                v=z[:,METHODS.index(m)]
                ref=[float(lookup[f,c][i][m]) for i in cal]
                np.testing.assert_allclose(v[:len(cal)],ref,rtol=0,atol=1e-10)
                larger=(v[:len(cal),None]>=v[None,len(cal):]).sum(axis=0)
                parts[m].append((larger,len(cal)))
        for m,rule in ARMS.items():
            for j,i in enumerate(unseen):
                b=[(int(u[j]),n) for u,n in parts[m]]
                if rule=="m05":
                    rank=sorted(Fraction(1+k,1+n) for k,n in b)[1]
                    flag=int(rank<=Fraction(1,20))
                else:
                    rank=Fraction(1+sum(k for k,_ in b),1+sum(n for _,n in b))
                    flag=int(rank<=Fraction(1,40))
                decisions.append(dict(fold=f,id=i,path=manifest[i]["path"],label=manifest[i]["label"],
                                      method=m,rule=rule,rank=rank,flag=flag))
    summary=[]
    for m,rule in ARMS.items():
        for label in ("films","porous"):
            byid=defaultdict(list)
            for r in decisions:
                if r["method"]==m and r["label"]==label:
                    byid[r["id"]].append(r["flag"])
            a=np.array(list(byid.values()))
            summary.append(dict(method=m,rule=rule,label=label,n=len(a),
                                **{f"fold{j}":v for j,v in enumerate(a.sum(0))},
                                any=a.any(axis=1).sum(),every=a.all(axis=1).sum()))
    return decisions,summary


def main(cache,output):
    meta,x,_,july,hard,_=inventory(cache)
    manifest,reps,unseen=representatives(meta)
    decisions,summary=undated(meta,x,manifest,unseen)
    output.mkdir(parents=True,exist_ok=False)
    save(output/"undated.csv",decisions)
    save(output/"undated_counts.csv",summary)
    save(output/"dated_counts.csv",dated_counts(meta,reps,july,hard))
    save(output/"clustering.csv",date_structure(meta,x,reps))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
