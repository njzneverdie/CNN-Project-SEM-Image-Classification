"""Score fixed test-only perturbations using the original calibration and reference banks."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import argparse
from hashlib import sha256
import json
from statistics import mean
import numpy as np
from evaluate import HERE,ROOT,read,digest,inputs,early_late,save,logratio
from perturb import CONDITIONS,query_ids,fingerprint

ARMS=(("texture","rank"),("texture","anchor"),("local","rank"),("pyramid","anchor"))


def queries(folder,op,ids):
    info=json.loads((folder/op/"params.json").read_text())
    tag={n:digest(HERE/n) for n in ("perturb.py","contrast.py","zoom.py","FOLLOW_UP.md")}
    if info!=dict(inputs=tag,condition=op,manifest=digest(ROOT/"results/manifest.csv")):
        raise ValueError("Transformed input mismatch")
    chunks=defaultdict(list)
    for first in range(0,len(ids),12):
        with np.load(folder/op/f"batch-{first:03}.npz",allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"],ids[first:first+12])
            if str(z["digest"])!=fingerprint(z):
                raise ValueError("Cache corruption")
            for key in ("texture","local","pyramid","pixel_digest"):
                chunks[key].append(z[key])
    values={k:np.concatenate(v) for k,v in chunks.items()}
    for key in ("texture","local","pyramid"):
        if not np.isfinite(values[key]).all():
            raise ValueError(key)
    return values


def anchors(root):
    def table(name):
        return [r for r in read((root/name).resolve()) if r["setting"]=="calendar"]
    ref=defaultdict(list)
    for r in table("components.csv"):
        if r["role"]=="cal":
            ref[r["method"],int(r["cal"])].append(float(r["score"]))
    cuts={(r["method"],int(r["cal"])):r for r in table("calibration.csv")}
    original={(r["method"],int(r["id"])):r for r in table("decisions.csv")}
    return ref,cuts,original


def classify(meta,features,ids,views,op,params):
    ref,cuts,original=params
    parts=defaultdict(list)
    components=[]
    for m in ("texture","local","pyramid"):
        value=features[m].copy()
        if op=="identity":
            np.testing.assert_allclose(views[m],value[ids],rtol=0,atol=1e-6)
        value[ids]=views[m]
        for c,negative,positive,cal,test in early_late(meta):
            np.testing.assert_array_equal(ids,test)
            if len(ref[m,c])!=len(cal):
                raise ValueError("Missing calibration")
            if value.ndim==1:
                scores=value[ids]
            else:
                scores=logratio(value,ids,negative,positive)
            control=cuts[m,c]
            b=(np.array(ref[m,c])[:,None]>=scores).sum(0)
            margins=(scores-float(control["anchor_cut"]))/float(control["iqr"])
            for i,s,o,v in zip(ids,scores,b,margins,strict=True):
                components.append(dict(condition=op,method=m,id=i,cal=c,score=s,over=o,margin=v))
                parts[m,i].append((int(o),v))
    decisions=[]
    for m,rule in ARMS:
        for j,i in enumerate(ids):
            pairs=parts[m,i]
            if len(pairs)!=3:
                raise ValueError("Incomplete rotations")
            rank=Fraction(1+sum(t[0] for t in pairs),1+sum(len(ref[m,c]) for c in range(3)))
            anchor=sorted(t[1] for t in pairs)[1]
            flag=int(rank<=Fraction(1,40) if rule=="rank" else anchor>0)
            before=int(original[m,i][rule+"_flag"])
            if op=="identity" and flag!=before:
                raise ValueError(f"Identity decisions changed for {i} {m} {rule}")
            decisions.append(dict(condition=op,method=m,rule=rule,id=i,date=meta[i]["date"],
                                  label=meta[i]["label"],rank=rank,anchor=anchor,
                                  original=before,flag=flag,pixel_digest=views["pixel_digest"][j]))
    return components,decisions


def summarize(decisions,hard,july,conditions):
    days,summary,stability=[],[],[]
    for m,rule in ARMS:
        all_rows=[r for r in decisions if r["method"]==m and r["rule"]==rule]
        for op in conditions:
            rows=[r for r in all_rows if r["condition"]==op]
            k=dict(condition=op,method=m,rule=rule)
            rates=[]
            for day in sorted({r["date"] for r in rows}):
                subset=[r for r in rows if r["date"]==day]
                label,={r["label"] for r in subset}
                n=len(subset)
                total=sum(r["flag"] for r in subset)
                days.append(dict(**k,date=day,label=label,n=n,flagged=total,
                                 flipped=sum(r["flag"]!=r["original"] for r in subset)))
                if label=="films":
                    rates.append(total/n)
            pos={r["id"] for r in rows if r["label"]=="porous"}
            old={r["id"] for r in rows if r["original"]}
            new={r["id"] for r in rows if r["flag"]}
            if len(rows)!=207 or len(pos)!=71:
                raise ValueError("Unexpected queries")
            summary.append(dict(**k,hard=len(hard&new),july=len(july&new),tp=len(pos&new),
                                fp=len(new-pos),flips=len(new^old),lost=len((old-new)&pos),
                                gained=len((new-old)&pos),new_fp=len((new-old)-pos),
                                removed_fp=len((old-new)-pos),day_fpr=mean(rates),worst_fpr=max(rates)))
        for i in sorted({r["id"] for r in all_rows}):
            rows={r["condition"]:r for r in all_rows if r["id"]==i}
            base=rows["identity"]
            stability.append(dict(method=m,rule=rule,id=i,label=base["label"],date=base["date"],
                                  flips=sum(r["flag"]!=base["flag"] for r in rows.values()),
                                  **{op:rows[op]["flag"] for op in conditions}))
    return days,summary,stability


def main(base,pyramid,root,cache,out,conditions):
    if len(set(conditions))!=len(conditions) or conditions[0]!="identity":
        raise ValueError("Include identity first without duplicate tests")
    meta,x,july,hard,_=inputs(base,HERE/"contrast.csv",pyramid)
    ids=query_ids()
    params=anchors(root)
    components,decisions=[],[]
    for op in conditions:
        q=queries(cache,op,ids)
        a,b=classify(meta,x,ids,q,op,params)
        components.extend(a)
        decisions.extend(b)
    days,summary,stability=summarize(decisions,hard,july,conditions)
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in (("components",components),("decisions",decisions),("days",days),
                      ("summary",summary),("stability",stability)):
        save(out/(name+".csv"),rows)
    data=dict(conditions=list(conditions),study=digest(root/"design.json"),
              source={n:digest(HERE/n) for n in ("stability.py","perturb.py","FOLLOW_UP.md")},
              outputs={p.name:digest(p) for p in sorted(out.glob("*.csv"))})
    (out/"design.json").write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
    print("Scored",len(decisions),"queries across",len(conditions),"conditions")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("base","pyramid","results","cache","out"):
        p.add_argument(a,type=Path)
    p.add_argument("--conditions",nargs="+",choices=CONDITIONS,default=CONDITIONS)
    a=p.parse_args()
    main(a.base,a.pyramid,a.results,a.cache,a.out,a.conditions)
