"""Single post-diagnosis repair: normalize local residuals by Q95 minus Q05."""
from fractions import Fraction
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from contrast import box, close, WIDTHS
from perturb import CONDITIONS, transform

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def score(x):
    q05,q95 = np.percentile(x,[5,95])
    energy = []
    for w in WIDTHS:
        y = box(x,w)
        energy.append(((close(y,w*5)-y)**2).mean())
    return dict(q05=float(q05),q95=float(q95),saturated_low=int((x==0).sum()),
                saturated_high=int((x==255).sum()),local=float(np.mean(energy)/max(1.,q95)**2),
                span=float(np.mean(energy)/max(1.,q95-q05)**2))


def test():
    x = np.random.default_rng(9).integers(0,256,size=(128,256)).astype(float)
    initial = score(x)
    for gain, shift in ((.5,0),(1.,-20),(1.,20),(2.,0),(1.5,11)):
        np.testing.assert_allclose(score(gain*x+shift)["span"],initial["span"],atol=1e-13,rtol=0)
    for z in (0.,255.,120.):
        require(score(np.full_like(x,z))["span"]==0,"Flat image")
    edge = score(np.where(x<128,0.,255.))
    require(edge["saturated_low"]+edge["saturated_high"]==x.size and
            edge["q95"]-edge["q05"]==255 and edge["local"]==edge["span"],"Binary saturation")
    z = np.zeros_like(x)
    z[0,0] = 255
    require(np.isfinite(score(z)["span"]) and score(z)["q95"]==0,"Floor")
    print("Ideal shifts, gains, flat, floor and saturation checks passed.",flush=True)


def features(images,cal,queries,meta):
    manifest = read(HERE.parent/"results/manifest.csv")
    expected = {(int(r["id"]),r["condition"]):r["pixel_digest"] for r in read(HERE/"pixels.csv")}
    old = {int(r["id"]):float(r["local"]) for r in read(HERE/"contrast.csv")}
    rows = {}
    for n,i in enumerate(sorted(cal|queries),1):
        path = images/manifest[i]["path"]
        require(digest(path)==manifest[i]["sha256"],"Input drift")
        with Image.open(path) as fp:
            native = fp.convert("L").crop((0,32,1023,544))
        for op in (("cal",) if i in cal else CONDITIONS):
            img = native if op=="cal" else transform(native,op)
            x = np.asarray(img.resize((384,192), Image.Resampling.LANCZOS))
            ph = sha256(x.tobytes()).hexdigest()
            if op!="cal":
                require(ph==expected[i,op],"Wrong view")
            values = score(x)
            if op in ("cal","identity"):
                require(abs(old[i]-values["local"])<1e-13,"Local score changed")
            rows[i,op] = dict(id=i,date=meta[i]["date"],label=meta[i]["label"],condition=op,
                              **values,pixel_digest=ph)
        if n%50==0:
            print(n,"of",len(cal|queries),"originals",flush=True)
    return rows


def run(images,out):
    require(not out.exists(),"Use a fresh output folder")
    test()
    roles = [r for r in read(HERE/"results/roles.csv") if r["setting"]=="calendar"]
    cal_ids = [int(r["id"]) for r in roles if r["role"]=="cal"]
    cal = set(cal_ids)
    cases = {int(r["id"]):r for r in read(HERE/"cases.csv")}
    queries = set(cases)
    meta = {int(r["id"]):r for r in read(HERE/"magnification.csv")}
    require(len(cal_ids)==len(cal)==95 and len(queries)==207 and not cal&queries, "Roles")
    require(cal=={i for i,r in meta.items() if r["label"]=="films" and r["date"]<"2015"} and
            queries=={i for i,r in meta.items() if r["date"]>="2015"}, "Calendar membership")
    data = features(images,cal,queries,meta)
    pos = {i for i in queries if meta[i]["label"]=="porous"}
    neg = queries-pos
    hard = {i for i,r in cases.items() if int(r["hard"])}
    july = {i for i in pos if meta[i]["date"]=="2015-07-01"}
    days = {d:{i for i in queries if meta[i]["date"]==d} for d in sorted({meta[i]["date"] for i in queries})}
    decisions,daily,summary = [],[],[]
    for m in ("local","span"):
        ref = [data[i,"cal"][m] for i in sorted(cal)]
        for op in CONDITIONS:
            k = dict(method=m,condition=op)
            ranks = {i:Fraction(1+sum(x>=data[i,op][m] for x in ref),1+len(ref)) for i in queries}
            hit = {i for i in queries if ranks[i]<=Fraction(1,40)}
            if op=="identity":
                before = hit
                if m=="local":
                    require(hit=={i for i in queries if int(cases[i]["local_rank"])},"Control decisions")
            added,removed = hit-before,before-hit
            changed = hit^before
            for i in sorted(queries):
                decisions.append(dict(**k,id=i,rank=ranks[i],flag=int(i in hit),original=int(i in before),hard=int(i in hard)))
            rates = []
            for day,group in days.items():
                label, = {meta[i]["label"] for i in group}
                daily.append(dict(**k,date=day,label=label,n=len(group),flagged=len(group&hit),
                                  flipped=len(group&changed)))
                if label=="films":
                    rates.append(len(group&hit)/len(group))
            tp,fp = len(hit&pos),len(hit&neg)
            summary.append(dict(**k,tp=tp,fp=fp,hard=len(hit&hard),july=len(hit&july),
                                lost=len(removed&pos),gained=len(added&pos),new_fp=len(added&neg),
                                removed_fp=len(removed&neg),flips=len(changed),worst_fpr=max(rates),
                                success=int(tp>=40 and fp<=6)))
    require(sum(r["flips"] for r in summary if r["condition"] in ("minus20","plus20") and
                r["method"]=="local")==49,"Offset control")
    out.mkdir(parents=True)
    for name,table in (("features",list(data.values())),("decisions",decisions),("days",daily),("summary",summary)):
        with (out/(name+".csv")).open("x",newline="") as fp:
            writer=csv.DictWriter(fp,fieldnames=table[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    names = ("RANGE_PLAN.md","range_score.py","contrast.py","perturb.py","results/roles.csv",
             "cases.csv","pixels.csv","contrast.csv","magnification.csv","../results/manifest.csv")
    locks = dict(inputs={n:digest(HERE/n) for n in names},
                 outputs={p.name:digest(p) for p in sorted(out.glob("*.csv"))})
    (out/"design.json").write_text(json.dumps(locks,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
