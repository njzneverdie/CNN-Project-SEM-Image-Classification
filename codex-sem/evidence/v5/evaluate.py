"""Evaluate the locked SEM-05 score and calibration comparisons."""
import argparse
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
sys.path.insert(0,str(ROOT/"v4"))
from study import inventory,groups,read,save,distances,fifth,digest
from forward import early_late

RULES=("rank","margin","anchor")
SETTINGS=("calendar","paired")


def inputs(base,contrast,pyramid):
    locks={"PROTOCOL.md":"240493c260f35c933784ac36b6296d38cf552ee6cb725b078dcfdd0cad6945a3",
           "../v4/results/design.json":"31456f852db5033c48d6f4ba2f8806a351a5bcfb0e62baa0238d0534ed163756",
           "../v4/forward/roles.csv":"2408c00a80c9639a249f63bfec66a8e0bf0768d756dd829dec4be852c220c890",
           "../v4/forward/decisions.csv":"9997a9756667809d44b9e1fc9d0aa1aeba8ad019a1d70bfeb83604190526a34e"}
    for s,h in locks.items():
        if digest(HERE/s)!=h:
            raise ValueError("Historical data changed: "+s)
    old=json.loads((ROOT/"v4/results/design.json").read_text())
    for s,h in old["inputs"].items():
        if digest(ROOT/s)!=h:
            raise ValueError(s)
    if digest(ROOT/"v4/results/decisions.csv")!=old["outputs"]["decisions.csv"]:
        raise ValueError("SEM-04 decisions changed")
    meta,features,_,july,hard,_=inventory(base)
    values={"texture":features["texture"]}
    if pyramid:
        with np.load(pyramid,allow_pickle=False) as z:
            ids=z["ids"]
            np.testing.assert_array_equal(ids,sorted(meta))
            if str(z["source"])!=digest(HERE/"zoom.py"):
                raise ValueError("Unknown feature generator")
            unit=lambda x:x/np.linalg.norm(x,axis=1)[:,None]
            expected=unit((values["texture"][ids]+z["level2"]+z["level4"])/3)
            np.testing.assert_allclose(z["pyramid"],expected,rtol=0,atol=1e-12)
            a=np.full_like(features["texture"],np.nan)
            a[ids]=z["pyramid"]
            values["pyramid"]=a
    if digest(contrast)!="c42416d61920d782a4b2e10033fa2c877328f8149cb9c388791446309c55cc90":
        raise ValueError("Unreviewed grayscale features")
    scalars={int(r["id"]):r for r in read(contrast.resolve())}
    if set(scalars)!=set(meta):
        raise ValueError("Incomplete grayscale inputs")
    for m in ("dark","thick","local"):
        a=np.full(472,np.nan)
        for i,r in scalars.items():
            a[i]=float(r[m])
        values[m]=a
    hashes={k:sha256(np.ascontiguousarray(v[sorted(meta)]).tobytes()).hexdigest()
            for k,v in values.items()}
    locks.update({s:digest(HERE/s) for s in ("contrast.py","zoom.py","evaluate.py")})
    return meta,values,july,hard,dict(inputs=locks,features=hashes,partial=not bool(pyramid))


def protocol(meta):
    for j,neg,pos,cal,test in early_late(meta):
        yield "calendar",0,j,neg,pos,cal,test
    for f in range(4):
        for j in range(4):
            if f!=j:
                yield "paired",f,j,*groups(meta,f,f,j)


def logratio(a,q,neg,pos):
    if len(pos)<5 or len(neg)<5:
        raise ValueError("Need at least five reference images from each class")
    df,dp=(fifth(distances(a[q],a[bank])) for bank in (neg,pos))
    if np.any(df<=0) or np.any(dp<=0):
        raise ValueError("Non-positive distance")
    return np.log(df/dp)


def component(meta,a,neg,pos,cal,test):
    qt=np.r_[cal,test]
    s=a[qt] if a.ndim==1 else logratio(a,qt,neg,pos)
    d=np.array([meta[i]["date"] for i in pos])
    ps=np.empty(len(pos))
    medians=[]
    for day in np.unique(d):
        chosen=(d==day)
        queries=pos[chosen]
        ps[chosen]=(a[queries] if a.ndim==1 else logratio(a,queries,neg,pos[~chosen]))
        medians.append(np.median(ps[chosen]))
    c,t=s[:len(cal)],s[len(cal):]
    q25,q75,q95=np.percentile(c,[25,75,95])
    scale=max(q75-q25,1e-12)
    high=c.max()
    anchor=np.mean(medians)
    cut=q95+max(0.,anchor-q95)/2
    info=dict(n=len(cal),q25=q25,q75=q75,iqr=scale,q95=q95,maximum=high,
              source_center=anchor,anchor_cut=cut)
    parts=dict(n=len(cal),over=(c[:,None]>=t).sum(0),margin=(t-high)/scale,anchor=(t-cut)/scale)
    return (ps,c,t),info,parts


def predict(meta,features):
    components,params,banks,decisions=[],[],[],[]
    totals={}
    for setting,f,j,neg,pos,cal,test in protocol(meta):
        k=dict(setting=setting,fold=f,cal=j)
        for role,ids in (("films",neg),("porous",pos),("cal",cal),("test",test)):
            banks.extend(dict(**k,id=i,role=role,date=meta[i]["date"]) for i in ids)
        for m,a in features.items():
            series,info,parts=component(meta,a,neg,pos,cal,test)
            params.append(dict(**k,method=m,**info))
            for role,ids,ss in zip(("positive","cal","test"),(pos,cal,test),series,strict=True):
                components.extend(dict(**k,method=m,role=role,id=i,score=s)
                                  for i,s in zip(ids,ss,strict=True))
            for h,i in enumerate(test):
                totals.setdefault((setting,f,m,i),[]).append(
                    (parts["n"],int(parts["over"][h]),parts["margin"][h],parts["anchor"][h]))
    for (setting,f,m,i),parts in totals.items():
        if len(parts)!=3:
            raise ValueError("Incomplete calibration rotations")
        n,b,margin,anchor=zip(*parts)
        rank=Fraction(1+sum(b),1+sum(n))
        u,v=sorted(margin)[1],sorted(anchor)[1]
        decisions.append(dict(setting=setting,fold=f,method=m,id=i,rank=rank,margin=u,anchor=v,
                              rank_flag=int(40*rank<=1),margin_flag=int(u>0),anchor_flag=int(v>0)))
    return banks,components,params,decisions


def old_results(setting):
    if setting=="calendar":
        return {int(r["id"]):(Fraction(r["rank"]),int(r["flag"]))
                for r in read("v4/forward/decisions.csv")
                if r["setting"]==setting and r["method"]=="ratio"}
    return {int(r["id"]):(Fraction(r["pooled"]),int(r["p025"]))
            for r in read("v4/results/decisions.csv") if r["offset"]=="0" and r["method"]=="ratio"}


def order_stats(rows,pos,rule):
    def signed(r):
        return -r[rule] if rule=="rank" else r[rule]
    a=[signed(r) for i,r in rows.items() if i in pos]
    b=[signed(r) for i,r in rows.items() if i not in pos]
    costs=[sum(y>=x for y in b) for x in a]
    return (sum((x>y)+0.5*(x==y) for x in a for y in b)/(len(a)*len(b)),
            sum(cost<=6 for cost in costs))


def report(meta,features,july,hard,decisions):
    summary,days,folds=[],[],[]
    for setting in SETTINGS:
        old=old_results(setting)
        pos={i for i in old if meta[i]["label"]=="porous"}
        neg=set(old)-pos
        previous={i for i in pos if old[i][1]}
        for m in features:
            rows={r["id"]:r for r in decisions if r["setting"]==setting and r["method"]==m}
            if set(rows)!=set(old):
                raise ValueError("Different test set")
            if m=="texture" and any((rows[i]["rank"],rows[i]["rank_flag"])!=old[i] for i in old):
                raise ValueError("SEM-04 ratio control mismatch")
            for rule in RULES:
                key=dict(setting=setting,method=m,rule=rule)
                calls={i for i,r in rows.items() if r[rule+"_flag"]}
                hits=pos&calls
                tp,fp,h,j=len(hits),len(neg&calls),len(hard&hits),len(july&hits)
                rates=[]
                for d in sorted({meta[i]["date"] for i in rows}):
                    ids={i for i in rows if meta[i]["date"]==d}
                    label,={meta[i]["label"] for i in ids}
                    days.append(dict(**key,date=d,label=label,n=len(ids),flagged=len(ids&calls)))
                    if label=="films":
                        rates.append(len(ids&calls)/len(ids))
                aucs=[]
                for f in sorted({r["fold"] for r in rows.values()}):
                    sub={i:r for i,r in rows.items() if r["fold"]==f}
                    auc,cap=order_stats(sub,pos,rule)
                    aucs.append(auc)
                    folds.append(dict(**key,fold=f,tp=len(hits&sub.keys()),fp=len(neg&calls&sub.keys()),
                                      positives=len(pos&sub.keys()),negatives=len(neg&sub.keys()),auc=auc))
                ok=(tp>=40 and fp<=6) if setting=="calendar" else (tp>=80 and fp<=11 and h>=1 and j>=22)
                summary.append(dict(**key,hard=h,july=j,tp=tp,fp=fp,tn=len(neg)-fp,fn=len(pos)-tp,
                                    gained=len(hits-previous),lost=len(previous-hits),
                                    worst_fpr=max(rates),day_fpr=mean(rates),auc=mean(aucs),
                                    ceiling=cap if setting=="calendar" else "",
                                    all_days=int(max(rates)<.05),success=int(ok)))
    return summary,days,folds


def main(base,contrast,pyramid,out):
    meta,x,july,hard,design=inputs(base,contrast,pyramid)
    banks,components,params,decisions=predict(meta,x)
    summary,days,folds=report(meta,x,july,hard,decisions)
    out.mkdir(exist_ok=False,parents=True)
    for name,rows in (("roles",banks),("components",components),("calibration",params),
                      ("decisions",decisions),("days",days),("folds",folds),("summary",summary)):
        save(out/(name+".csv"),rows)
    design["outputs"]={p.name:digest(p) for p in sorted(out.glob("*.csv"))}
    (out/"design.json").write_text(json.dumps(design,sort_keys=True,indent=2)+"\n")
    print("Partial" if design["partial"] else "Full",len(decisions),"combined rank rows")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("base","contrast","out"):
        parser.add_argument(k,type=Path)
    opt=parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--pyramid",type=Path)
    opt.add_argument("--partial",action="store_true")
    a=parser.parse_args()
    main(a.base,a.contrast,a.pyramid,a.out)
