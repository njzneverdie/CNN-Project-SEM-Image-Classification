"""Frozen SEM-04 calendar cohort. Acquisition-confounding examples, never a classifier."""
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
META="v5/magnification.csv"
OLD="v4/forward/decisions.csv"
SPLIT="v2/results/splits.csv"
MANIFEST="results/manifest.csv"
HASHES={
    META:"3f2d256babd168346456502dcfa3ca2f68619ce79c917412134179bc2448e05b",
    OLD:"9997a9756667809d44b9e1fc9d0aa1aeba8ad019a1d70bfeb83604190526a34e",
    SPLIT:"0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    MANIFEST:"23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
}
LABELS=("films","porous")


def check(ok,message):
    if not ok:
        raise ValueError(message)


def read(name):
    raw=(ROOT/name).read_bytes()
    check(sha256(raw).hexdigest()==HASHES[name],name)
    return list(csv.DictReader(raw.decode().splitlines()))


def inputs():
    meta=read(META)
    splits=read(SPLIT)
    fields={r["path"]:r["group"] for r in splits if r["scheme"]=="image"}
    manifests=read(MANIFEST)
    old=[r for r in read(OLD) if (r["setting"],r["method"],r["rule"])==("calendar","ratio","p025")]
    by_id={r["id"]:r for r in old}
    check(len(by_id)==len(old)==207,"wrong calendar test roster")
    check(len(meta)==len({r["id"] for r in meta})==352,"wrong dated roster")
    for r in meta:
        m=manifests[int(r["id"])]
        check(r["path"]==m["path"] and r["label"]==m["label"],"manifest order")
        r["rep"]=fields[r["path"]]==m["sha256"]
        r["magnification_x"]=int(r["magnification_x"])
        r["pixel"]=Fraction(int(r["scale_nm"]),int(r["bar_px"]))
        r["early"]=r["date"]<"2015-01-01"
        if r["early"]:
            check(r["id"] not in by_id,"source leakage")
            continue
        previous=by_id.pop(r["id"])
        check((r["label"],r["date"])==(previous["label"],previous["date"]),"wrong case")
        r["rank"]=Fraction(previous["rank"])
        r["flag"]=int(previous["flag"])
        check(r["flag"]==int(r["rank"]<=Fraction(1,40)),"historic rank mismatch")
    check(not by_id,"missing cases")
    return meta


def strata(rows,keys):
    result=defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def label_counts(rows):
    counts=Counter(r["label"] for r in rows)
    return [counts[k] for k in LABELS]


def verdict(counts):
    # Resolve any ties as films. Only the early labels enter these examples.
    f,p=counts
    return int(p>f)


def shortcuts(a,b):
    result=[]
    for name,keys in [("voltage",("eht_kv",)),("signal",("signal",)),
                      ("both",("eht_kv","signal"))]:
        seen=strata(a,keys)
        model={k:verdict(label_counts(v)) for k,v in seen.items()}
        fallback=verdict(label_counts(a))
        for phase,items in [("source_fit",a),("later",b)]:
            def key(r):
                return tuple(r[k] for k in keys)
            for label in LABELS:
                sub=[r for r in items if r["label"]==label]
                unknown=sum(key(r) not in seen for r in sub)
                flags=sum(model.get(key(r),fallback) for r in sub)
                if phase=="later":
                    print(name,label,"also flagged by SEM-04",
                          sum(r["flag"]*model.get(key(r),fallback) for r in sub))
                result.append(dict(example=name,phase=phase,label=label,n=len(sub),
                                   absent_keys=unknown,flags=flags))
    return result


def comparable(a,b,criterion):
    if criterion=="exact":
        return a["magnification_x"]==b["magnification_x"]
    var="pixel" if criterion=="pixel2" else "magnification_x"
    return max(a[var],b[var])<=2*min(a[var],b[var])


def pair_summary(keys,rows,record):
    """Rates count each incident vertex once. Pair concordance counts edges."""
    pos=[r for r in rows if r["label"]=="porous"]
    neg=[r for r in rows if r["label"]=="films"]
    pairs=list(product(pos,neg))
    filters={"all":pairs}
    for k in ("exact","mag2","pixel2"):
        filters[k]=[(p,f) for p,f in pairs if comparable(p,f,k)]
    filters["outside2"]=[(p,f) for p,f in pairs if not comparable(p,f,"mag2")]
    within={x["id"] for pair in filters["mag2"] for x in pair}
    filters["overlap"]=[(p,f) for p,f in pairs if p["id"] in within and f["id"] in within]
    filters["unmatched"]=[(p,f) for p,f in pairs if p["id"] not in within and f["id"] not in within]
    check(len(filters["mag2"])+len(filters["outside2"])==len(pairs),"pair split")
    for k,pair_list in filters.items():
        if k=="unmatched":
            fset=[f for f in neg if f["id"] not in within]
            pset=[p for p in pos if p["id"] not in within]
        elif k=="all":
            fset,pset=neg,pos
        else:
            fset=list({f["id"]:f for _,f in pair_list}.values())
            pset=list({p["id"]:p for p,_ in pair_list}.values())
        wins=sum(p["rank"]<f["rank"] for p,f in pair_list)
        ties=sum(p["rank"]==f["rank"] for p,f in pair_list)
        n=len(pair_list)
        auc=(2*wins+ties)/(2*n) if n else ""
        record.append(dict(**keys,scope=k,films=len(fset),film_errors=sum(r["flag"] for r in fset),
                           porous=len(pset),hits=sum(r["flag"] for r in pset),pairs=n,wins=wins,
                           ties=ties,losses=n-wins-ties,concordance=auc))
    check(not pairs or set(x["id"] for edge in pairs for x in edge)=={r["id"] for r in rows},
          "incomplete cross-product")


def support(data,unit):
    a=[r for r in data if r["early"]]
    b=[r for r in data if not r["early"]]
    sa,sb=(strata(rows,("eht_kv","signal")) for rows in (a,b))
    strata_rows,pair_rows=[],[]
    pair_summary(dict(unit=unit,eht_kv="all",signal="all"),b,pair_rows)
    for v,s in sorted(sa.keys()|sb.keys(),key=lambda z:(float(z[0]),z[1])):
        key=dict(unit=unit,eht_kv=v,signal=s)
        old,new=sa[v,s],sb[v,s]
        f0,p0=label_counts(old)
        f1,p1=label_counts(new)
        calc=lambda g:sum(r["flag"] for r in new if r["label"]==g)
        strata_rows.append(dict(**key,source_films=f0,source_porous=p0,
                                later_films=f1,later_porous=p1,
                                v4_fp=calc("films"),v4_tp=calc("porous"),
                                source_dates=len({r["date"] for r in old}),
                                later_film_dates=len({r["date"] for r in new if r["label"]=="films"}),
                                later_porous_dates=len({r["date"] for r in new if r["label"]=="porous"})))
        if f1 and p1:
            pair_summary(key,new,pair_rows)
    return strata_rows,pair_rows


def save(out,name,rows):
    with (out/("support_"+name+".csv")).open("x",newline="",encoding="utf-8") as fp:
        writer=csv.DictWriter(fp,rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    data=inputs()
    a,b=([r for r in data if r["early"]==value] for value in (True,False))
    check(label_counts(a)==[95,50] and label_counts(b)==[136,71],"wrong periods")
    check(not ({r["date"] for r in data if r["label"]=="films"} &
               {r["date"] for r in data if r["label"]=="porous"}),"new common date")
    result=shortcuts(a,b)
    cells,pairs=support(data,"image")
    reps=[r for r in data if r["rep"]]
    check(len(reps)==348,"wrong field count")
    more,comparisons=support(reps,"field")
    out.mkdir(parents=True,exist_ok=False)
    save(out,"cells",cells+more)
    save(out,"pairs",pairs+comparisons)
    save(out,"shortcuts",result)
    print("Checked 352 dated images, 348 known field representatives and 207 prior calendar outcomes.")


if __name__=="__main__":
    main(Path(sys.argv[1]))
