"""Source-day omissions and exact test-day redistributions for SEM-05."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import product,combinations_with_replacement
import json
from math import factorial,prod
import os
from pathlib import Path
from statistics import median

for name in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
from evaluate import HERE,early_late,inputs,read,save,digest

ARMS=(("texture","rank"),("texture","anchor"),("local","rank"),("pyramid","anchor"))
PLAN="9e1b1a554f9169b134996e12e7036d0cbc964c80a1a50bc513bbf8bd0b5f5504"


def require(ok,why):
    if not ok:
        raise ValueError(why)


def full_results(path,design,test):
    path=path.resolve()
    d=json.loads((path/"design.json").read_text())
    require(all(d[k]==v for k,v in design.items()),"Full SEM-05 inputs/feature mismatch")
    for name in ("decisions","summary","days","roles","components","calibration","folds"):
        p=path/(name+".csv")
        require(digest(p)==d["outputs"][p.name],"Changed main table: "+name)
    rows=[r for r in read(path/"decisions.csv") if r["setting"]=="calendar"]
    index={(r["method"],int(r["id"])):r for r in rows}
    require(len(index)==len(rows) and set(index)==set(product(d["features"],test)),
            "Unexpected calendar roster")
    return index


def distances(x,source,test):
    # Audit with actual vector differences instead of the production Gram matrix.
    table=np.full((len(x),len(x)),np.nan)
    ids=np.array(sorted(source|test))
    vectors=x[ids]
    for j in source:
        table[ids,j]=np.linalg.norm(vectors-x[j],axis=1)
    return table


def ratio(dist,queries,negative,positive):
    def fifth(bank):
        require(len(bank)>=5,"Insufficient bank")
        return np.sort(dist[np.ix_(queries,bank)],axis=1)[:,4]
    a,b=fifth(negative),fifth(positive)
    require(np.all((a>0)&(b>0)),"Nonpositive distance")
    return np.log(a/b)


def rotations(meta,original,removed,test):
    folds=[]
    covered=[]
    for j,neg,pos,cal,q in original:
        bank,positive,calib=([int(i) for i in block if i not in removed] for block in (neg,pos,cal))
        allids=bank+positive+calib+list(q)
        require(j==len(folds) and set(q)==test and len(allids)==len(set(allids))
                and set(allids)==set(meta)-removed,"Unexpected source or test membership")
        seen={}
        for role,group in (("films",bank),("porous",positive),("cal",calib),("test",q)):
            for i in group:
                for f in ("date","group"):
                    k=f,meta[i][f]
                    require(seen.setdefault(k,role)==role,"Date or linked field leakage")
                if role!="test":
                    require((meta[i]["date"]<"2015-01-01") and
                            meta[i]["label"]==("porous" if role=="porous" else "films"),
                            "Invalid reference label/date")
        covered.extend(calib)
        folds.append((bank,positive,calib))
    require(len(folds)==3 and len(covered)==len(set(covered)) and
            set(covered)=={i for i in set(meta)-test-removed if meta[i]["label"]=="films"},
            "Calibration coverage")
    return folds


def predict(method,feature,meta,folds,test):
    q=sorted(test)
    counts=np.zeros(len(q),dtype=int)
    anchors=[]
    n=0
    for films,pos,cal in folds:
        probes=cal+q
        values=feature[probes] if method=="local" else ratio(feature,probes,films,pos)
        c,t=values[:len(cal)],values[len(cal):]
        require(np.isfinite(values).all(),"Nonfinite score")
        counts+=(c[:,None]>=t).sum(axis=0)
        n+=len(cal)
        dates=sorted({meta[i]["date"] for i in pos})
        if method=="local" or not cal or len(dates)<2:
            continue
        centers=[]
        for day in dates:
            held=[i for i in pos if meta[i]["date"]==day]
            other=[i for i in pos if meta[i]["date"]!=day]
            centers.append(median(ratio(feature,held,films,other)))
        q25,q75,high=np.percentile(c,[25,75,95])
        cut=(high+max(high,sum(centers)/len(centers)))/2
        anchors.append((t-cut)/max(q75-q25,1e-12))
    rank={i:Fraction(int(k)+1,n+1) for i,k in zip(q,counts,strict=True)}
    anchor=({i:float(v) for i,v in zip(q,np.median(anchors,axis=0),strict=True)}
            if len(anchors)==3 else None)
    return {"rank":rank,"anchor":anchor}


def distribution(groups):
    """Count permutations directly and cross-check against multinomial weights."""
    n=len(groups)
    def rate(sample):
        a,b=zip(*(groups[i] for i in sample))
        return Fraction(sum(a),sum(b))
    counts=Counter(rate(s) for s in product(range(n),repeat=n))
    check=Counter()
    for indices in combinations_with_replacement(range(n),n):
        k=prod(factorial(v) for v in Counter(indices).values())
        check[rate(indices)]+=factorial(n)//k
    require(counts==check and sum(counts.values())==n**n,"Resampling multiplicities")
    return counts


def quantile(hist,p):
    # Left inverse of the empirical CDF, including atoms at exactly p.
    total=sum(hist.values())
    cumulative=0
    for rate in sorted(hist):
        cumulative+=hist[rate]
        if cumulative*p.denominator>=total*p.numerator:
            return rate
    raise ValueError("Invalid quantile")


def redistribute(meta,test,flags):
    positives,negatives=[],[]
    for date in sorted({meta[i]["date"] for i in test}):
        ids={i for i in test if meta[i]["date"]==date}
        label,={meta[i]["label"] for i in ids}
        target=positives if label=="porous" else negatives
        target.append((len(ids&flags),len(ids)))
    require((len(positives),len(negatives))==(2,6),"Wrong target-day counts")
    t,f=distribution(positives),distribution(negatives)
    # The Cartesian product of the class-specific histograms is exact.
    a=sum(n for v,n in t.items() if v>=Fraction(40,71))*sum(f.values())
    b=sum(n for v,n in f.items() if v<Fraction(1,20))*sum(t.values())
    total=sum(t.values())*sum(f.values())
    both=sum(u*v for r,u in t.items() for s,v in f.items() if r>=Fraction(40,71) and s<Fraction(1,20))
    require(total==186624 and both*total==a*b,"Joint enumeration")
    row=dict(samples=total,tp_pass=a,fp_pass=b,joint_pass=both,joint_share=Fraction(both,total))
    for name,h in (("tpr",t),("fpr",f)):
        for suffix,k in (("q025",1),("q50",20),("q975",39)):
            row[name+"_"+suffix]=quantile(h,Fraction(k,40))
    return row


def metrics(flags,old,pos,neg,july,hard):
    count=lambda g:len(flags&g)
    tp,fp=count(pos),count(neg)
    up,down=flags-old,old-flags
    return dict(tp=tp,fp=fp,tn=len(neg)-fp,fn=len(pos)-tp,hard=count(hard),july=count(july),
                gained=len(up&pos),lost=len(down&pos),added_fp=len(up&neg),removed_fp=len(down&neg),
                hard_gained=len(up&hard),hard_lost=len(down&hard),success=int(tp>=40 and fp<=6))


def analyze(meta,x,july,hard,main):
    test={i for i,r in meta.items() if r["date"]>="2015-01-01"}
    pos={i for i in test if meta[i]["label"]=="porous"}
    neg=test-pos
    source=set(meta)-test
    dates=sorted({meta[i]["date"] for i in source})
    require((len(pos),len(neg),len(dates))==(71,136,10),"Calendar size")
    folds=list(early_late(meta))
    features={k:(x[k] if k=="local" else distances(x[k],source,test))
              for k in ("texture","local","pyramid")}
    omissions,changes,cases,samples=[],[],[],[]
    baseline,history={},{}
    largest=0.
    for date in ["full",*dates]:
        removed={i for i in source if meta[i]["date"]==date}
        label,={meta[i]["label"] for i in removed} if removed else {""}
        reduced=rotations(meta,folds,removed,test)
        sizes=[len(c) for _,_,c in reduced]
        require((min(sizes)==0)==(date=="2013-09-30"),"Unexpected empty fold")
        why="empty_calibration" if not min(sizes) else "single_porous_day" if label=="porous" else ""
        values={m:predict(m,f,meta,reduced,test) for m,f in features.items()}
        for arm in ARMS:
            m,k=arm
            key=dict(method=m,rule=k)
            s=values[m][k]
            require((s is None)==bool(k=="anchor" and why),"Incorrect availability")
            flags=None if s is None else {i for i,v in s.items() if (v<=Fraction(1,40) if k=="rank" else v>0)}
            if date=="full":
                baseline[arm]=flags
                for i,v in s.items():
                    ref=main[m,i]
                    error=abs(v-(Fraction(ref[k]) if k=="rank" else float(ref[k])))
                    largest=max(largest,float(error))
                    require(error<=(0 if k=="rank" else 1e-10) and int(ref[k+"_flag"])==int(i in flags),
                            "Full library mismatch")
                samples.append(dict(**key,**redistribute(meta,test,flags)))
            old=baseline[arm]
            history[arm,date]=flags
            if m=="local" and label=="porous":
                require(flags==old and all(s[i]==Fraction(main[m,i]["rank"]) for i in test),
                        "Porous deletion changed local rank")
            result=metrics(flags or set(),old,pos,neg,july,hard)
            omissions.append(dict(**key,omitted=date,label=label,removed=len(removed),
                cal_n0=sizes[0],cal_n1=sizes[1],cal_n2=sizes[2],n_positive=len(reduced[0][1]),
                status=why if s is None else "ok",**(result if s is not None else dict.fromkeys(result,""))))
            if date!="full" and s is not None:
                for i in sorted(test):
                    changes.append(dict(**key,omitted=date,id=i,date=meta[i]["date"],label=meta[i]["label"],
                        hard=int(i in hard),base_flag=int(i in old),flag=int(i in flags),score=s[i]))
    for arm in ARMS:
        m,k=arm
        missing=[d for d in dates if history[arm,d] is None]
        for i in sorted(hard):
            old=int(i in baseline[arm])
            calls={d:int(i in history[arm,d]) for d in dates if d not in missing}
            cases.append(dict(method=m,rule=k,id=i,base_flag=old,available=len(calls),flagged=sum(calls.values()),
                              min_flag=min(calls.values()),max_flag=max(calls.values()),
                              flipped_dates="|".join(d for d in calls if calls[d]!=old),
                              unavailable_dates="|".join(missing)))
    require(tuple(map(len,(omissions,changes,cases,samples)))==(44,7038,44,4),"Incomplete output")
    print("Full library verified. Maximum absolute score difference",largest)
    return dict(omissions=omissions,changes=changes,cases=cases,redistribution=samples)


def main(base,pyramid,results,out):
    if out.exists():
        raise FileExistsError(out)
    require(digest(HERE/"DAY_PLAN.md")==PLAN,"Changed analysis plan")
    require(quantile({0:1,1:39},Fraction(1,40))==0 and
            quantile({0:1,1:1},Fraction(1,2))==0,"CDF boundary tests")
    meta,x,july,hard,design=inputs(base,HERE/"contrast.csv",pyramid)
    test={i for i,r in meta.items() if r["date"]>="2015-01-01"}
    rows=full_results(results,design,test)
    tables=analyze(meta,x,july,hard,rows)
    design["inputs"].update({s:digest(HERE/s) for s in ("DAY_PLAN.md","day_effects.py","contrast.csv")})
    design["main_design"]=digest(results/"design.json")
    out.mkdir(parents=True,exist_ok=False)
    for name,records in tables.items():
        save(out/(name+".csv"),records)
        print(name,len(records))
    design["outputs"]={p.name:digest(p) for p in sorted(out.glob("*.csv"))}
    (out/"design.json").write_text(json.dumps(design,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("base","pyramid","results","out"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    main(args.base,args.pyramid,args.results,args.out)
