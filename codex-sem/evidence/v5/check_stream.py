"""Rebuild day-delayed SEM decisions from frozen features without importing the scorers."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite,log
import os
from pathlib import Path
from statistics import median

for var in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LOCKS={
    "results/manifest.csv":"23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    "v2/dates.csv":"2506bf1d357b89a3cde44a745b66e76ac41b8b7da7a3f9b064dbef08dbcd25f0",
    "v2/results/splits.csv":"0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    "v3/results/july.csv":"755bf0a8383d0cf59fbebaaaefce62da55d6c8d4df4ecfeee50a9d7b83e6930c",
    "v4/results/design.json":"31456f852db5033c48d6f4ba2f8806a351a5bcfb0e62baa0238d0534ed163756",
    "v4/forward/decisions.csv":"9997a9756667809d44b9e1fc9d0aa1aeba8ad019a1d70bfeb83604190526a34e",
    "v5/FOLLOW_UP.md":"60589f88ee29eeb8e1aded277ad3f310df434f5edacea20d0a31ce14a727be75",
    "v5/PROTOCOL.md":"240493c260f35c933784ac36b6296d38cf552ee6cb725b078dcfdd0cad6945a3",
}
SCALAR_HASH="c42416d61920d782a4b2e10033fa2c877328f8149cb9c388791446309c55cc90"
KEYS={"roles":"policy date cal id","availability":"policy date",
      "decisions":"policy date method rule id","calibration":"policy date cal method",
      "days":"policy method rule date","summary":"policy method rule"}


def check(ok,issue):
    if not ok:
        raise ValueError(issue)


def rows(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp,strict=True))


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


class Check:
    def __init__(self,path,partial):
        self.tables={}
        self.error=0.0
        design=json.loads((path/"design.json").read_text())
        check(design["partial"] is partial,"Partial mode mismatch")
        inputs=["../v4/forward/decisions.csv","../v4/forward/roles.csv","../v4/results/design.json",
                "PROTOCOL.md","contrast.py","evaluate.py","zoom.py","stream.py","FOLLOW_UP.md"]
        check({s:digest(HERE/s) for s in inputs}==design["inputs"],"Changed scoring inputs")
        check({k+".csv":digest(path/(k+".csv")) for k in KEYS}==design["outputs"],"Changed tables")
        self.features=design["features"]
        for name,fields in KEYS.items():
            data=rows(path/(name+".csv"))
            table={tuple(r[f] for f in fields.split()):r for r in data}
            check(len(table)==len(data),f"Duplicate key in {name}")
            self.tables[name]=table

    def row(self,name,key,**expected):
        item=self.tables[name].pop(tuple(map(str,key)))
        check(set(item)==set(KEYS[name].split())|set(expected),f"Unexpected {name} header")
        for k,v in expected.items():
            if isinstance(v,float):
                err=abs(float(item[k])-v)
                check(isfinite(err) and err<=1e-10,f"Incorrect {name} {key} {k}")
                self.error=max(self.error,err)
            else:
                check(str(v)==item[k],f"Incorrect {name} {key} {k}")


def direct(x,ids):
    """Use direct subtraction on individual vectors, no Gram product."""
    distance=np.full((max(ids)+1,max(ids)+1),np.nan)
    for i,v in zip(ids,x,strict=True):
        distance[i,ids]=np.linalg.norm(x-v,axis=1)
    return distance


def features(base,contrast,pyramid,ids,expected):
    with np.load(base,allow_pickle=False) as fp:
        raw=fp["texture"]
    old=json.loads((ROOT/"v4/results/design.json").read_text())
    check(sha256(raw.tobytes()).hexdigest()==old["features"]["texture"],"Changed texture embedding")
    check(digest(contrast)==SCALAR_HASH,"Changed scalar values")
    local={int(r["id"]):float(r["local"]) for r in rows(contrast)}
    check(set(local)==set(ids),"Wrong scalar IDs")
    vectors={"texture":raw[ids].astype(float)}
    if pyramid:
        with np.load(pyramid,allow_pickle=False) as fp:
            np.testing.assert_array_equal(ids,fp["ids"])
            check(str(fp["source"])==digest(HERE/"zoom.py"),"Changed pyramid extractor")
            summed=vectors["texture"]+fp["level2"]+fp["level4"]
            merged=summed/np.linalg.norm(summed,axis=1)[:,None]
            np.testing.assert_allclose(merged,fp["pyramid"],atol=1e-12,rtol=0)
            vectors["pyramid"]=fp["pyramid"]
    hashes={k:sha256(x.tobytes()).hexdigest() for k,x in vectors.items()}
    hashes["local"]=sha256(np.array([local[i] for i in ids],dtype=float).tobytes()).hexdigest()
    check(hashes==expected,"Changed input feature hash")
    return {k:direct(x,ids) for k,x in vectors.items()},local


def percentile(seq,pct):
    y=sorted(seq)
    k,t=divmod((len(y)-1)*pct,100)
    return y[k]+t/100*(y[k+1]-y[k])


def audit(base,contrast,output,pyramid):
    check({s:digest(ROOT/s) for s in LOCKS}==LOCKS,"Frozen inputs changed")
    result=Check(output,pyramid is None)
    idx={r["path"]:i for i,r in enumerate(rows(ROOT/"results/manifest.csv"))}
    meta={idx[r["path"]]:r for r in rows(ROOT/"v2/results/splits.csv") if r["scheme"]=="date"}
    printed={idx[r["path"]]:r["date"] for r in rows(ROOT/"v2/dates.csv") if r["date"]}
    check(len(idx)==472 and len(meta)==352 and {i:r["date"] for i,r in meta.items()}==printed,
          "Acquisition dates do not match the printed dates")
    d=defaultdict(list)
    for i,r in meta.items():
        d[r["date"]].append(i)
    labels={}
    for t,g in d.items():
        labels[t],={meta[i]["label"] for i in g}
    timeline=sorted(t for t in d if t>="2015-01-01")
    july=set(d["2015-07-01"])
    hard=july-{idx[r["path"]] for r in rows(ROOT/"v3/results/july.csv") if r["flag"]=="1"}
    pos={i for t in timeline if labels[t]=="porous" for i in d[t]}
    neg={i for t in timeline if labels[t]=="films" for i in d[t]}
    check((len(hard),len(july),len(pos),len(neg))==(11,50,71,136),"Test roster")
    old={int(r["id"]):(Fraction(r["rank"]),int(r["flag"]))
         for r in rows(ROOT/"v4/forward/decisions.csv") if r["setting"]=="calendar" and r["method"]=="ratio"}
    dist,local=features(base,contrast,pyramid,sorted(meta),result.features)
    arms=[("texture","rank"),("texture","anchor"),("local","rank")]
    if pyramid:
        arms.append(("pyramid","anchor"))
    fixed=defaultdict(set)
    checked=0
    for policy in ("fixed","films","porous","both"):
        hits=defaultdict(set)
        for day in timeline:
            source=[t for t in d if t<day and (t<"2015-01-01" or policy in ("both",labels[t]))]
            pdays=sorted(t for t in source if labels[t]=="porous")
            fdays=sorted((t for t in source if labels[t]=="films"),key=lambda t:(-len(d[t]),t))
            buckets=[[],[],[]]
            for t in fdays:
                min(buckets,key=len).extend(d[t])
            porous=set(sum([d[t] for t in pdays],[]))
            n=sum(map(len,buckets))
            result.row("availability",(policy,day),film_dates="|".join(sorted(fdays)),
                       porous_dates="|".join(pdays),films=n,porous=len(porous),n_test=len(d[day]))
            parts=defaultdict(list)
            for j,cs in enumerate(buckets):
                films=set(sum(buckets,[]))-set(cs)
                for role,group in zip(("films","porous","cal","test"),[films,porous,cs,d[day]],strict=True):
                    for i in group:
                        result.row("roles",(policy,day,j,i),role=role,acquired=meta[i]["date"])
                for method in (*dist,"local"):
                    def score(i):
                        if method=="local":
                            return local[i]
                        row=dist[method][i]
                        p=porous-set(d[meta[i]["date"]])
                        return log(sorted(row[list(films)])[4]/sorted(row[list(p)])[4])
                    c=[score(i) for i in cs]
                    center=sum(median(score(i) for i in d[t]) for t in pdays)/len(pdays)
                    q25,q75,top=(percentile(c,k) for k in (25,75,95))
                    shift=(top+max(top,center))/2
                    scale=max(q75-q25,1e-12)
                    result.row("calibration",(policy,day,j,method),n=len(c),q25=q25,q75=q75,iqr=scale,
                               q95=top,maximum=max(c),anchor_cut=shift,source_center=center)
                    for i in d[day]:
                        q=score(i)
                        parts[method,i].append((q,sum(y>=q for y in c),(q-shift)/scale))
            for m,k in arms:
                for i in d[day]:
                    scores,over,margins=zip(*parts[m,i])
                    rank=Fraction(1+sum(over),1+n)
                    anchor=median(margins)
                    flag=int(rank<=Fraction(1,40) if k=="rank" else anchor>0)
                    if policy=="fixed" and (m,k)==("texture","rank"):
                        check((rank,flag)==old[i],"SEM-04 control")
                    result.row("decisions",(policy,day,m,k,i),rank=rank,flag=flag,
                               anchor=anchor if k=="anchor" else "",
                               **{f"exceed{j}":v for j,v in enumerate(over)},
                               **{f"score{j}":v for j,v in enumerate(scores)})
                    checked+=1
                    if flag:
                        hits[m,k].add(i)
        if policy=="fixed":
            fixed=hits
        for m,k in arms:
            a,b=hits[m,k],fixed[m,k]
            rates=[]
            for day in timeline:
                group=set(d[day])
                result.row("days",(policy,m,k,day),label=labels[day],n=len(group),flagged=len(group&a),
                           added=len(group&(a-b)),removed=len(group&(b-a)))
                if labels[day]=="films":
                    rates.append(Fraction(len(group&a),len(group)))
            tp,fp=len(a&pos),len(a&neg)
            result.row("summary",(policy,m,k),tp=tp,fp=fp,tn=len(neg-a),fn=len(pos-a),
                       july=len(a&july),hard=len(a&hard),gained=len(pos&(a-b)),lost=len(pos&(b-a)),
                       added_fp=len(neg&(a-b)),removed_fp=len(neg&(b-a)),worst_fpr=float(max(rates)),
                       day_fpr=float(sum(rates)/len(rates)),all_days=int(max(rates)*20<1),
                       success=int(tp>=40 and fp*20<len(neg)))
    check(not any(result.tables.values()),"Unexpected output rows")
    print("Verified",checked,"streaming decisions and all six tables. Maximum absolute error:",result.error)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base","contrast","out"):
        parser.add_argument(name,type=Path)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pyramid",type=Path)
    mode.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    audit(args.base,args.contrast,args.out,args.pyramid)
