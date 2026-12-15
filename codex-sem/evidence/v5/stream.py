"""Sequential, date-delayed labels for the locked SEM-05 calendar comparison."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, median
import json
import os

for var in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
from evaluate import HERE, inputs, component, read, save, digest, old_results, early_late

START = "2015-01-01"
POLICIES = {"fixed":(), "films":("films",), "porous":("porous",), "both":("films","porous")}
ARMS = (("texture","rank"),("texture","anchor"),("local","rank"),("pyramid","anchor"))
LOCK = "60589f88ee29eeb8e1aded277ad3f310df434f5edacea20d0a31ce14a727be75"


def check(ok,issue):
    if not ok:
        raise ValueError(issue)


def partition(history):
    film_days=defaultdict(list)
    porous=[]
    for i,r in sorted(history.items()):
        if r["label"]=="films":
            film_days[r["date"]].append(i)
        else:
            porous.append(i)
    bins=[[] for _ in range(3)]
    for date in sorted(film_days,key=lambda d:(-len(film_days[d]),d)):
        j=min(range(3),key=lambda k:(len(bins[k]),k))
        bins[j].extend(film_days[date])
    for j,cal in enumerate(bins):
        bank=sorted(i for k,g in enumerate(bins) if k!=j for i in g)
        yield j,np.array(bank),np.array(porous),np.array(sorted(cal))


def check_rotation(meta,policy,date,bank,pos,cal,test):
    # Check source IDs by date, independently of the incrementally maintained history.
    allowed={i for i,r in meta.items() if r["date"]<START or
             (r["date"]<date and r["label"] in POLICIES[policy])}
    probes={i for i,r in meta.items() if r["date"]==date}
    check(set(test)==probes and len(test)==len(probes),"Incomplete day or repeated test ID")
    parts=(bank,pos,cal)
    check(set.union(*map(set,parts))==allowed and sum(map(len,parts))==len(allowed),
          "Source leak, duplicate, missing or ineligible ID")
    seen={}
    for role,ids in (("films",bank),("porous",pos),("cal",cal),("test",test)):
        for i in ids:
            r=meta[i]
            if role!="test":
                check(r["date"]<date and r["label"]==("porous" if role=="porous" else "films"),
                      "Current/future date or wrong label in source")
            for key in ("date","group"):
                check(seen.setdefault(r[key],role)==role,"One date/field split across roles")
    counts=Counter(meta[i]["date"] for i in pos)
    check(len(bank)>=5 and len(pos)-max(counts.values())>=5 and len(cal)>0,
          "Insufficient bank with the positive query date excluded")


def negative_tests(meta):
    early={i:r for i,r in meta.items() if r["date"]<START}
    future=sorted({r["date"] for r in meta.values() if r["date"]>=START})
    today=future[0]
    test=[i for i,r in meta.items() if r["date"]==today]
    later=next(i for i,r in meta.items() if r["date"]>today)
    late_film=next(i for i,r in meta.items() if r["date"]>=START and r["label"]=="films")
    _,b,p,c=next(partition(early))
    b,p,c=list(b),list(p),list(c)
    check_rotation(meta,"fixed",today,b,p,c,test)
    second=[i for i,r in meta.items() if r["date"]==future[1]]
    corrupted=[
        ("fixed",today,b,p+[test[0]],c,test), ("fixed",today,b,p+[later],c,test),
        ("fixed",today,b+[late_film],p,c,test), ("fixed",today,b[1:],p,c,test),
        ("fixed",today,b+[c[0]],p,c,test), ("fixed",today,b+[c[0]],p,c[1:],test),
        ("fixed",today,b,p,c,test[:-1]), ("fixed",today,b,p,c,test+test[:1]),
        ("films",future[1],b,p+test,c,second), ("both",future[1],b,p,c,second)]
    for args in corrupted:
        try:
            check_rotation(meta,*args)
        except ValueError:
            continue
        raise AssertionError("Invalid source plan accepted")
    print("Rejected",len(corrupted),"invalid chronological plans.")


def legacy(meta,features):
    """Recompute the one-shot calendar control before using any updates."""
    old=old_results("calendar")
    gold=defaultdict(list)
    roster={}
    for j,b,p,c,t in early_late(meta):
        roster[j]=tuple(map(set,(b,p,c)))
        for m,a in features.items():
            _,_,part=component(meta,a,b,p,c,t)
            for k,i in enumerate(t):
                gold[m,i].append((part["n"],int(part["over"][k]),float(part["anchor"][k])))
    controls={}
    for key,v in gold.items():
        n,e,h=zip(*v)
        rank=Fraction(1+sum(e),1+sum(n))
        controls[key]=(rank,median(h))
        if key[0]=="texture":
            check((rank,int(rank<=Fraction(1,40)))==old[key[1]],"SEM-04 historical decision mismatch")
    check(len(old)==207 and len(controls)==len(features)*207,"Incomplete fixed controls")
    return roster,controls


def simulate(meta,features):
    fixed_roster,gold=legacy(meta,features)
    early={i:r for i,r in meta.items() if r["date"]<START}
    sequence=sorted({r["date"] for r in meta.values() if r["date"]>=START})
    availability,roles,params,decisions=[],[],[],[]
    for policy,updates in POLICIES.items():
        history=early.copy()
        for date in sequence:
            test=np.array(sorted(i for i,r in meta.items() if r["date"]==date))
            heads=dict(policy=policy,date=date)
            counts=Counter(r["label"] for r in history.values())
            available={label:sorted({r["date"] for r in history.values() if r["label"]==label})
                       for label in ("films","porous")}
            availability.append(dict(**heads,films=counts["films"],porous=counts["porous"],
                film_dates="|".join(available["films"]),porous_dates="|".join(available["porous"]),
                n_test=len(test)))
            # Restrict the indexed feature cache to source members and current queries.
            usable=sorted(set(history)|set(test))
            masked={m:np.full_like(a,np.nan) for m,a in features.items()}
            for m,a in features.items():
                masked[m][usable]=a[usable]
            raw=defaultdict(list)
            calibration_ids=[]
            for j,b,p,c in partition(history):
                check_rotation(meta,policy,date,b,p,c,test)
                calibration_ids.extend(c)
                if policy=="fixed" or date==sequence[0]:
                    check(tuple(map(set,(b,p,c)))==fixed_roster[j],"Wrong initial 2013 calibration split")
                for role,ids in (("films",b),("porous",p),("cal",c),("test",test)):
                    roles.extend(dict(**heads,cal=j,role=role,id=i,acquired=meta[i]["date"]) for i in ids)
                for m,a in masked.items():
                    # The scorer receives only earlier labels and no values from future dates.
                    (ps,cal_scores,query_scores),info,part=component(history,a,b,p,c,test)
                    check(np.isfinite(np.r_[ps,cal_scores,query_scores]).all(),"Invalid or masked feature used")
                    params.append(dict(**heads,cal=j,method=m,**info))
                    for k,i in enumerate(test):
                        val=float(query_scores[k])
                        count=sum(float(z)>=val for z in cal_scores)
                        edge=(val-info["anchor_cut"])/info["iqr"]
                        check(count==part["over"][k] and abs(edge-part["anchor"][k])<=1e-10,
                              "Score-to-rank mismatch")
                        raw[m,i].append((int(part["n"]),count,val,float(edge)))
            check(len(calibration_ids)==counts["films"]==len(set(calibration_ids)),
                  "Film calibration coverage")
            for m,rule in ARMS:
                if m not in features:
                    continue
                for i in test:
                    n,over,z,edges=zip(*raw[m,i])
                    rank=Fraction(1+sum(over),1+sum(n))
                    anchor=median(edges)
                    flag=int(rank<=Fraction(1,40)) if rule=="rank" else int(anchor>0)
                    if policy=="fixed" or date==sequence[0]:
                        q,h=gold[m,i]
                        check(q==rank and abs(h-anchor)<=1e-10 and (anchor>0)==(h>0),
                              "Sequential vs one-shot predictions")
                    decisions.append(dict(**heads,method=m,rule=rule,id=i,
                        **{f"score{k}":v for k,v in enumerate(z)},
                        **{f"exceed{k}":v for k,v in enumerate(over)},
                        rank=rank,anchor=anchor if rule=="anchor" else "",flag=flag))
            # Simulate full feedback only after the whole day was scored.
            for i in test:
                if meta[i]["label"] in updates:
                    history[i]=meta[i]
    return availability,roles,params,decisions


def summarize(meta,features,july,hard,decisions):
    test={i for i,r in meta.items() if r["date"]>=START}
    pos={i for i in test if meta[i]["label"]=="porous"}
    neg=test-pos
    check((len(pos),len(neg))==(71,136) and max(meta[i]["date"] for i in pos)<
          min(meta[i]["date"] for i in neg),"Unexpected acquisition timeline")
    by_day=defaultdict(set)
    for i in test:
        by_day[meta[i]["date"]].add(i)
    days,summary=[],[]
    for m,rule in ARMS:
        if m not in features:
            continue
        calls={}
        for policy in POLICIES:
            key=dict(policy=policy,method=m,rule=rule)
            rows=[r for r in decisions if all(r[k]==v for k,v in key.items())]
            check({r["id"] for r in rows}==test and len(rows)==207,"Wrong test denominator")
            flags={r["id"] for r in rows if r["flag"]}
            calls[policy]=flags
            old=calls["fixed"]
            rates=[]
            for date,group in sorted(by_day.items()):
                label,={meta[i]["label"] for i in group}
                hits=len(group&flags)
                days.append(dict(**key,date=date,label=label,n=len(group),flagged=hits,
                                 added=len((flags-old)&group),removed=len((old-flags)&group)))
                if label=="films":
                    rates.append(hits/len(group))
            tp,fp=len(flags&pos),len(flags&neg)
            summary.append(dict(**key,hard=len(hard&flags),july=len(july&flags),tp=tp,fp=fp,
                tn=len(neg)-fp,fn=len(pos)-tp,gained=len((flags-old)&pos),lost=len((old-flags)&pos),
                added_fp=len((flags-old)&neg),removed_fp=len((old-flags)&neg),worst_fpr=max(rates),
                day_fpr=mean(rates),all_days=int(max(rates)<0.05),success=int(tp>=40 and fp<=6)))
        check(calls["films"]&pos==calls["fixed"]&pos and calls["both"]&pos==calls["porous"]&pos,
              "Later film feedback affected earlier porous calls")
        check(all(v&july==calls["fixed"]&july for v in calls.values()),"July queried with unseen labels")
        if m=="local":
            check(calls["porous"]==calls["fixed"] and calls["both"]==calls["films"],
                  "Positive feedback affected a film-only rule")
    return days,summary


def main(base,contrast,out,pyramid):
    if out.exists():
        raise FileExistsError(out)
    check(digest(HERE/"FOLLOW_UP.md")==LOCK,"Supplementary protocol changed")
    meta,x,july,hard,design=inputs(base,contrast,pyramid)
    features={m:a for m,a in x.items() if m in {k for k,_ in ARMS}}
    design["features"]={k:v for k,v in design["features"].items() if k in features}
    design["inputs"].update({s:digest(HERE/s) for s in ("stream.py","FOLLOW_UP.md")})
    negative_tests(meta)
    tables=simulate(meta,features)
    days,summary=summarize(meta,features,july,hard,tables[-1])
    out.mkdir(exist_ok=False,parents=True)
    for name,rows in zip(("availability","roles","calibration","decisions","days","summary"),
                         (*tables,days,summary),strict=True):
        save(out/(name+".csv"),rows)
    design["outputs"]={p.name:digest(p) for p in sorted(out.glob("*.csv"))}
    (out/"design.json").write_text(json.dumps(design,indent=2,sort_keys=True)+"\n")
    print("Partial" if pyramid is None else "Full",len(tables[-1]),"calls on 207 unique test images")
    for r in summary:
        print(r["method"],r["rule"],r["policy"],"TP",r["tp"],"FP",r["fp"],"success",r["success"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("base","contrast","out"):
        parser.add_argument(name,type=Path)
    opt=parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--pyramid",type=Path)
    opt.add_argument("--partial",action="store_true")
    a=parser.parse_args()
    main(a.base,a.contrast,a.out,a.pyramid)
