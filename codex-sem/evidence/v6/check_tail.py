"""Recompute training as a recurrence on all projections. No imports from the scorer."""
import os
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import sys

for k in ("OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np

HERE = Path(__file__).resolve().parent


def check(ok, note):
    if not ok:
        raise ValueError(note)


def read(p):
    with p.open() as fp:
        return list(csv.DictReader(fp))


def equal_days(indices, dates):
    names = np.array([dates[i] for i in indices])
    return np.mean([(names==d)/sum(names==d) for d in sorted(set(names))],axis=0)


def film_mass(s, tail):
    if not tail:
        return np.ones(len(s))/len(s)
    # Fill rank positions, then average the boundary mass across ties.
    order = np.argsort(-s,kind="stable")
    mass = len(s)/20
    ranks = np.clip(mass-np.arange(len(s)),0.,1.)/mass
    a = np.zeros_like(s)
    a[order] = ranks
    edge = s[order[int(np.ceil(mass))-1]]
    tied = s==edge
    a[tied] = a[tied].mean()
    return a


def refit(gram, n, weights, tail):
    scores = np.zeros(len(gram))
    average = np.zeros_like(scores)
    # Work in the space of model scores, without the training vector coefficients.
    for t in range(1,513):
        fw = film_mass(scores[:n],tail)
        diff = scores[:n,None]-scores[None,n:]
        grad = np.exp(-np.logaddexp(0,-diff))*np.outer(fw,weights)
        deriv = np.concatenate([grad.sum(1),-grad.sum(0)])
        scores = scores-(gram@deriv + .01*scores)/np.sqrt(t)
        if t>256:
            average += scores
    return scores, average/256


def validate(base,root):
    with np.load(base,allow_pickle=False) as fp:
        z = fp["texture"]
        check(sha256(z.tobytes()).hexdigest()=="33755a14dbf8733b15511d1f0a3415f085f1082cd00fc762fb0037fe21f1b7c8","Texture")
        x = z.astype(float)
    groups = defaultdict(list)
    dates = {}
    for r in read(HERE/"../v4/forward/roles.csv"):
        if r["setting"]=="calendar":
            i = int(r["id"])
            dates[i] = r["date"]
            groups[int(r["cal"]),r["role"]].append(i)
    entries = {}
    for name in ("fits","weights","components"):
        index = {}
        for r in read(root/(name+".csv")):
            key = (r["omitted"],int(r["cal"]),r["method"])
            if name!="components":
                key += (r["excluded"],)
            if name!="fits":
                key += (int(r["id"]),)
            check(key not in index,"Duplicated entry")
            index[key] = r
        entries[name] = index
    maxerr = defaultdict(float)
    def same(row,col,value):
        d = abs(value-float(row[col]))
        check(d<1e-8,f"Discrepancy in {col}: {d}")
        maxerr[col]=max(maxerr[col],float(d))

    check(len(entries["fits"])==144,"Fit count")
    counted = defaultdict(int)
    for key,r in entries["fits"].items():
        omitted,c,method,excluded = key
        tail = method=="upper_tail"
        check(method in ("upper_tail","all_films"),"Unexpected method")
        films = sorted(i for i in groups[c,"films"] if dates[i]!=omitted)
        pos = sorted(i for i in groups[c,"porous"] if dates[i]!=excluded)
        if excluded=="none":
            target = sorted(i for i in groups[c,"cal"]+groups[c,"test"] if dates[i]!=omitted)
        else:
            target = sorted(i for i in groups[c,"porous"] if dates[i]==excluded)
        check(target and not set(dates[i] for i in target)&set(dates[i] for i in films+pos),"Date overlap")
        nf = len(films)
        check(nf==int(r["n_films"]) and len(pos)==int(r["n_porous"]),"Fit membership")
        train = x[films+pos]
        gram = train@train.T
        wp = equal_days(pos,dates)
        last,avg = refit(gram,nf,wp,tail)
        # Reconstruct a primal vector from its projections with least squares.
        # Duplicate source features are allowed. Only the column space matters.
        coefs = np.linalg.lstsq(gram,np.column_stack((last,avg)),rcond=1e-12)[0]
        vectors = train.T@coefs
        norms = np.linalg.norm(vectors,axis=0)
        same(r,"initial",np.log(2.))
        same(r,"norm",norms[1])
        for k,(col,s) in enumerate((("final",last),("averaged",avg))):
            mass = np.outer(film_mass(s[:nf],tail),wp)
            losses = np.logaddexp(0,s[:nf,None]-s[None,nf:])
            same(r,col,(mass*losses).sum()+.005*norms[k]**2)
        mass = film_mass(avg[:nf],tail)
        check(int((mass>0).sum())==int(r["active"]),"Tail support")
        for i,score,weight in zip(films,avg[:nf],mass,strict=True):
            row = entries["weights"].pop((*key,i))
            check(row["date"]==dates[i],"Date")
            same(row,"score",score)
            same(row,"weight",weight)
            counted["weights"] += 1
        midpoint = (equal_days(films,dates)@avg[:nf] + wp@avg[nf:])/2
        projected = ((x[target]@vectors[:,1])-midpoint)/norms[1]
        for i,s in zip(target,projected,strict=True):
            row = entries["components"].pop((*key[:3],i))
            same(row,"score",s)
            counted["components"] += 1
    check(not entries["weights"] and not entries["components"],"Unconsumed rows")
    print("Verified 144 fits",dict(counted),"maximum differences",dict(maxerr))


if __name__=="__main__":
    validate(*map(Path,sys.argv[1:]))
