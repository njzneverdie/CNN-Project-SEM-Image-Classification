"""Locked scale comparison. See FOLLOW_UP.md. Never fit to later images."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean, median
import sys

for var in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np

from evaluate import HERE, ROOT, RULES, inputs, early_late, distances, fifth, order_stats
from evaluate import save, read, digest, old_results


METHODS=("texture","pyramid","zoom2","zoom4","physical","minimum")
MAG_HASH="3f2d256babd168346456502dcfa3ca2f68619ce79c917412134179bc2448e05b"
TABLES=("components","calibration","decisions","summary","days")


def check(ok,why):
    if not ok:
        raise ValueError(why)


def scales(file,meta):
    check(digest(file)==MAG_HASH,"Unexpected source metadata")
    rows=read(file.resolve())
    check(len(rows)==len(meta) and {int(r["id"]) for r in rows}==set(meta),"Spacing roster")
    nm=np.full(472,np.nan)
    for r in rows:
        i=int(r["id"])
        check(r["path"]==meta[i]["path"],"Source identity")
        nm[i]=int(r["scale_nm"])/int(r["bar_px"])
        check(nm[i]>0 and abs(nm[i]-float(r["nm_per_px"]))<=5.1e-10,"Spacing unit")
    return nm


def offsets(q,r):
    """Signed level difference. Positive means zoom the coarser query, never both."""
    delta=np.log2(q[:,None])-np.log2(r[None,:])
    # Use a roundoff allowance on the two decision ties and the 2x audit boundary.
    step=(np.sign(delta)*((abs(delta)>.5+1e-12).astype(int)+(abs(delta)>1.5+1e-12))).astype(int)
    residual=np.exp2(abs(delta-step))
    return step,residual


def comparisons(levels,nm,query,bank):
    step,residual=offsets(nm[query],nm[bank])
    base,two,four,pooled=levels
    dist=lambda a,b: distances(a[query],b[bank])
    native=dist(base,base)
    aligned=native.copy()
    minimum=native.copy()
    for j,a in enumerate((two,four),1):
        for offset,d in ((j,dist(a,base)),(-j,dist(base,a))):
            np.copyto(aligned,d,where=(step==offset))
            np.minimum(minimum,d,out=minimum)
    return dict(texture=native,pyramid=dist(pooled,pooled),
                zoom2=dist(two,two),zoom4=dist(four,four),physical=aligned,
                minimum=minimum),residual


def check_roles(meta,plans):
    expected={(int(r["cal"]),int(r["id"])):(r["date"],r["role"])
              for r in read("v4/forward/roles.csv") if r["setting"]=="calendar"}
    for c,films,porous,cal,test in plans:
        sets=[films,porous,cal,test]
        check(sum(map(len,sets))==len(set(np.concatenate(sets)))==len(meta),"Overlap in roles")
        for key in ("group","date"):
            values=[{meta[i][key] for i in members} for members in sets]
            check(sum(map(len,values))==len(set.union(*values)),"Role overlap in "+key)
        for role,ids in zip(("films","porous","cal","test"),sets,strict=True):
            for i in ids:
                day=meta[i]["date"]
                check((day>="2015-01-01")==(role=="test"),"Date boundary")
                check(expected.pop((c,int(i)))==(day,role),"Changed role")
    check(not expected and len(plans)==3,"Calendar incomplete")


def batch(meta,levels,nm,c,query,role,films,porous,coverage):
    scores={}
    for name,bank in (("films",films),("porous",porous)):
        check(len(bank)>=5 and not {meta[i]["date"] for i in query}&
              {meta[i]["date"] for i in bank},"Forbidden day or insufficient references")
        # Stable sort in original manifest order for top-five audit ties.
        check(all(np.diff(bank)>0),"Reference order")
        ds,residual=comparisons(levels,nm,query,bank)
        scores[name]={m:fifth(v) for m,v in ds.items()}
        bad=residual>2+1e-12
        top_bad={}
        for m in ("physical","minimum"):
            order=np.argsort(ds[m],axis=1,kind="stable")[:,:5]
            top_bad[m]=np.take_along_axis(bad,order,axis=1).sum(1)
        for j,i in enumerate(query):
            n=int(bad[j].sum())
            coverage.append(dict(cal=c,role=role,id=i,label=meta[i]["label"],bank=name,
                                 n=len(bank),within2=len(bank)-n,beyond2=n,
                                 min_factor=float(residual[j].min()),
                                 physical_5_bad=top_bad["physical"][j],minimum_5_bad=top_bad["minimum"][j]))
    check(all(np.all(np.isfinite(a)&(a>0)) for d in scores.values() for a in d.values()),
          "Nonpositive or nonfinite neighbor distance")
    return {m:np.log(scores["films"][m]/scores["porous"][m]) for m in METHODS}


def score(meta,levels,nm,plans):
    check_roles(meta,plans)
    components,params,coverage,combined=[],[],[],defaultdict(list)
    for c,films,porous,cal,test in plans:
        series={}
        for role,ids in (("cal",cal),("test",test)):
            series[role]=batch(meta,levels,nm,c,ids,role,films,porous,coverage)
        day=np.array([meta[i]["date"] for i in porous])
        series["positive"]={m:np.full(len(porous),np.nan) for m in METHODS}
        for d in sorted(set(day)):
            use=day==d
            values=batch(meta,levels,nm,c,porous[use],"positive",films,porous[~use],coverage)
            for m in METHODS:
                series["positive"][m][use]=values[m]
        for m in METHODS:
            key=dict(setting="calendar",fold=0,cal=c,method=m)
            for role,ids in (("positive",porous),("cal",cal),("test",test)):
                for i,v in zip(ids,series[role][m],strict=True):
                    components.append(dict(**key,role=role,id=i,score=v))
            a,b,t=[series[k][m] for k in ("positive","cal","test")]
            center=mean(float(np.median(a[day==d])) for d in sorted(set(day)))
            q25,q75,q95=np.percentile(b,[25,75,95])
            iqr=max(q75-q25,1e-12)
            cut=q95+max(0.,center-q95)/2
            high=max(b)
            params.append(dict(**key,n=len(cal),q25=q25,q75=q75,iqr=iqr,q95=q95,
                               maximum=high,source_center=center,anchor_cut=cut))
            for i,x in zip(test,t,strict=True):
                combined[m,i].append((len(b),int(np.count_nonzero(b>=x)),(x-high)/iqr,(x-cut)/iqr))
    decisions=[]
    for (m,i),parts in combined.items():
        check(len(parts)==3,"Incomplete rotations")
        counts,exceed,margin,anchor=zip(*parts)
        rank=Fraction(1+sum(exceed),1+sum(counts))
        u,v=median(margin),median(anchor)
        decisions.append(dict(setting="calendar",fold=0,method=m,id=i,rank=rank,margin=u,anchor=v,
                              rank_flag=int(40*rank<=1),margin_flag=int(u>0),anchor_flag=int(v>0)))
    return components,params,decisions,coverage


def summarize(meta,july,hard,decisions):
    old=old_results("calendar")
    pos={i for i in old if meta[i]["label"]=="porous"}
    neg=set(old)-pos
    prev={i for i in pos if old[i][1]}
    check((len(pos),len(neg),len(prev))==(71,136,70),"Historical roster")
    summary,days=[],[]
    for m in METHODS:
        rows={r["id"]:r for r in decisions if r["method"]==m}
        check(set(rows)==set(old),"Unexpected queries")
        for rule in RULES:
            key=dict(setting="calendar",method=m,rule=rule)
            calls={i for i,r in rows.items() if r[rule+"_flag"]}
            hit=calls&pos
            tp,fp=len(hit),len(calls&neg)
            rates=[]
            for day in sorted({meta[i]["date"] for i in old}):
                g={i for i in old if meta[i]["date"]==day}
                label,={meta[i]["label"] for i in g}
                days.append(dict(**key,date=day,label=label,n=len(g),flagged=len(calls&g)))
                if label=="films":
                    rates.append(len(calls&g)/len(g))
            auc,cap=order_stats(rows,pos,rule)
            summary.append(dict(**key,hard=len(hard&hit),july=len(july&hit),tp=tp,fp=fp,
                                tn=len(neg)-fp,fn=len(pos)-tp,gained=len(hit-prev),
                                lost=len(prev-hit),worst_fpr=max(rates),day_fpr=mean(rates),
                                auc=auc,ceiling=cap,all_days=int(max(rates)<.05),
                                success=int(tp>=40 and fp<=6)))
    return summary,days


def compare_controls(results,tables,methods=("texture","pyramid")):
    for name in TABLES:
        original=[r for r in read((results/(name+".csv")).resolve())
                  if r["setting"]=="calendar" and r["method"] in methods]
        current=[r for r in tables[name] if r["method"] in methods]
        check(len(original)==len(current)>0,(name,"Missing control rows"))
        for a,b in zip(original,current,strict=True):
            check(a.keys()==b.keys(),(name,"Unexpected fields"))
            for col,v in b.items():
                if isinstance(v,(float,np.floating)):
                    ok=abs(float(a[col])-v)<=1e-10
                else:
                    ok=a[col]==str(v)
                check(ok,(name,col,v,a[col]))


def describe(coverage):
    # Count query-reference comparisons with repetitions, then distinct queries.
    for label in ("films","porous"):
        for bank in ("films","porous"):
            rows=[r for r in coverage if (r["role"],r["label"],r["bank"])==("test",label,bank)]
            counts={k:sum(r[k] for r in rows)
                    for k in ("n","beyond2","physical_5_bad","minimum_5_bad")}
            print("Query",label,"bank",bank,len(rows),"rotated queries",counts,
                  "none",len({r["id"] for r in rows if not r["within2"]}),
                  "under five",len({r["id"] for r in rows if r["within2"]<5}),
                  "worst minimum factor",max(r["min_factor"] for r in rows))


def self_test():
    spacing=np.exp2(np.array([0.,.5,1.5,-.5,-1.5,.501,1.501,-.501,-1.501,3.,3.001]))
    shifts,residual=offsets(spacing,np.ones(1))
    np.testing.assert_array_equal(shifts[:,0],[0,0,1,0,-1,1,2,-1,-2,2,2])
    check(abs(residual[-2,0]-2)<1e-12 and residual[-1,0]>2,"Twofold boundary")
    rng=np.random.default_rng(530)
    levels=[rng.normal(size=(len(spacing),11)) for _ in range(4)]
    q,r=np.arange(6),np.arange(6,len(spacing))
    ds,error=comparisons(levels,spacing,q,r)
    back,errback=comparisons(levels,spacing,r,q)
    np.testing.assert_allclose(error,errback.T,rtol=0,atol=1e-12)
    for m in METHODS:
        np.testing.assert_allclose(ds[m],back[m].T,rtol=0,atol=1e-12)
    for h,i in enumerate(q):
        for j,k in enumerate(r):
            options=[]
            for a,b in ((0,0),(1,0),(0,1),(2,0),(0,2)):
                mismatch=abs(np.log2((spacing[i]/2**a)/(spacing[k]/2**b)))
                dist=np.linalg.norm(levels[a][i]-levels[b][k])
                options.append((round(mismatch,11),a+b,dist))
            best=min(options)
            np.testing.assert_allclose([ds["physical"][h,j],ds["minimum"][h,j],error[h,j]],
                                       [best[2],min(d for _,_,d in options),2**best[0]],rtol=0,atol=1e-10)
    print("Passed half-step, scale limit, five-pair enumeration and exchange symmetry tests.")


def main(base,zoom,mag,results,out):
    self_test()
    meta,feat,july,hard,lock=inputs(base,HERE/"contrast.csv",zoom)
    design=json.loads((results/"design.json").read_text())
    check(design["partial"] is False and lock["features"]==design["features"],"Main feature hashes")
    for name,h in design["outputs"].items():
        check(digest(results/name)==h,name)
    with np.load(zoom,allow_pickle=False) as z:
        levels=[feat["texture"]]
        for k in ("level2","level4"):
            x=z[k]
            check(x.shape==(352,6208),k)
            np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,rtol=0,atol=1e-10)
            a=np.full_like(feat["texture"],np.nan)
            a[z["ids"]]=x
            levels.append(a)
            lock["features"][k]=sha256(x.tobytes()).hexdigest()
    levels.append(feat["pyramid"])
    nm=scales(mag,meta)
    components,params,decisions,coverage=score(meta,levels,nm,list(early_late(meta)))
    summary,days=summarize(meta,july,hard,decisions)
    tables=dict(components=components,calibration=params,decisions=decisions,summary=summary,days=days)
    compare_controls(results,tables)
    tables["mismatch"]=coverage
    check([len(v) for v in tables.values()]==[5196,18,1242,18,144,1732],"Unexpected table sizes")
    lock["inputs"].update({"magnification.csv":digest(mag),"results/design.json":digest(results/"design.json"),
                           "FOLLOW_UP.md":digest(HERE/"FOLLOW_UP.md"),"match.py":digest(Path(__file__))})
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():
        save(out/(name+".csv"),rows)
    lock["outputs"]={p.name:digest(p) for p in sorted(out.glob("*.csv"))}
    (out/"design.json").write_text(json.dumps(lock,indent=2,sort_keys=True)+"\n")
    describe(coverage)
    for row in summary:
        print(row["method"],row["rule"],"TP",row["tp"],"FP",row["fp"],"hard",row["hard"])
    print("Exact control decisions and matching components. Wrote",out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
