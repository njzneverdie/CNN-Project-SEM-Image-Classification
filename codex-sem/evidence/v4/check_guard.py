"""Audit guard outcomes by rebuilding pixel codes, roles and distances independently."""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import math
from pathlib import Path

from check_scores import inputs, pair_distances
from verify import Study, match, provenance, require, table
import numpy as np

HERE = Path(__file__).resolve().parent
LOCKS = {
    "GUARD_PLAN.md":"f4942647348a020195d8f91201dc0e076ccb67b93b92effedb780cec1f63f90d",
    "guard.py":"36f632a23f1721ee31f062dc14217c6bd63c8ddb577032e659f751bc01803204",
    "forward/roles.csv":"2408c00a80c9639a249f63bfec66a8e0bf0768d756dd829dec4be852c220c890",
    "forward/decisions.csv":"9997a9756667809d44b9e1fc9d0aa1aeba8ad019a1d70bfeb83604190526a34e",
}
DETAIL = "5992f1c6b644574cc83a97bd62b1c611e69b5b723023b21183c64676371cf0fb"
POLICIES = ("texture","nearer","lbp","agreement")


def uniform(byte):
    # An 8-bit word is uniform when all ones form one circular run.
    count = byte.bit_count()
    doubled = byte | (byte << 8)
    mask = (1 << count)-1
    return count if any((doubled >> start) & mask == mask for start in range(8)) else 9


LUT = np.array([uniform(k) for k in range(256)],dtype=np.uint8)


def lbp(image):
    x = image.astype(np.float64)
    h,w = x.shape
    blocks = []
    for r in (1,2,4,8):
        target = x[r:-r,r:-r]
        codes = np.zeros_like(target,dtype=np.uint8)
        for bit in range(8):
            # Start at right, then move toward top. Reversing the order preserves the code.
            angle = bit*math.pi/4
            y,z = round(-r*math.sin(angle),14),round(r*math.cos(angle),14)
            a,b = math.floor(y),math.floor(z)
            u,v = y-a,z-b
            sample = np.zeros_like(target)
            for dy,wy in ((a,1-u),(a+1,u)):
                for dx,wx in ((b,1-v),(b+1,v)):
                    if wx*wy:
                        sample += (wx*wy)*x[r+dy:h-r+dy,r+dx:w-r+dx]
            codes |= (sample >= target-1e-10).astype(np.uint8) << bit
        hist = np.bincount(LUT[codes].ravel(),minlength=10)
        blocks.extend(np.sqrt(hist/(4*target.size)))
    return np.array(blocks)


def descriptors(base, ids):
    with np.load(base,allow_pickle=False) as cache:
        images = cache["detail"]
    require(sha256(images.tobytes()).hexdigest()==DETAIL,"Changed pixels")
    require(sum(LUT<9)==58 and LUT[0]==0 and LUT[255]==8 and LUT[85]==9, "Uniform LUT")
    flat = np.full((33,39),28)
    np.testing.assert_array_equal(lbp(flat).reshape(4,10)[:,8],np.full(4,0.5))
    ramp = np.indices(flat.shape).sum(axis=0)
    np.testing.assert_array_equal(lbp(ramp),lbp(3*np.rot90(ramp)+4))
    result = np.full((len(images),40),np.nan)
    for i in ids:
        result[i] = lbp(images[i])
    np.testing.assert_allclose(np.linalg.norm(result[ids],axis=1),1,rtol=0,atol=1e-12)
    return result


def plans(s):
    for f in range(4):
        for c in range(4):
            if c!=f:
                yield ("paired",f,c), (s.films-s.film[f]-s.film[c],s.porous-s.pos[f],
                                        s.film[c],s.film[f]|s.pos[f])
    early = {i for i,r in s.data.items() if r["date"] < "2015-01-01"}
    films,porous = early & s.films,early & s.porous
    tests = set(s.data)-early
    require((len(films),len(porous),len(tests))==(95,50,207),"Calendar roles")
    by_date = {d:g for d,g in s.by_day.items() if g <= films}
    bins = [set(),set(),set()]
    for day in sorted(by_date,key=lambda d:(-len(by_date[d]),d)):
        which = min(range(3),key=lambda c:(len(bins[c]),c))
        bins[which].update(by_date[day])
    require(list(map(len,bins))==[35,30,30],"Calendar calibration sizes")
    for c,g in enumerate(bins):
        yield ("calendar",0,c),(films-g,porous,g,tests)


def check_roles(s, roles):
    rows = {(int(r["cal"]),int(r["id"])):r for r in table(HERE/"forward/roles.csv")
            if r["setting"]=="calendar"}
    banks = {(int(r["film"]),int(r["cal"]),int(r["id"])):r["label"]
             for r in table(HERE/"results/banks.csv") if r["offset"]=="0"}
    for (setting,f,c),groups in roles.items():
        require(set.union(*groups)==set(s.data) and sum(map(len,groups))==352,"Partition")
        for field in ("group","date"):
            values = [{s.data[i][field] for i in g} for g in groups]
            require(sum(map(len,values))==len(set.union(*values)),f"Overlapping {field}")
        for role,group in zip(("films","porous","cal","test"),groups):
            for i in group:
                if setting=="calendar":
                    match(rows.pop((c,i)),dict(role=role,fold=0,date=s.data[i]["date"],
                                              label=s.data[i]["label"]),"Calendar roles")
                elif role in ("films","porous"):
                    require(banks.pop((f,c,i))==role, "Paired bank membership")
    require(not banks and not rows,"Unexpected reference rows")


def remeasure(s, roles, arrays):
    distances,decisions = {},{}
    parts = defaultdict(list)
    for method,x in arrays.items():
        d = pair_distances(x,sorted(s.data))
        for (setting,f,c),(films,porous,cal,test) in roles.items():
            scores,votes = {},{}
            for i in cal|test:
                a = float(sorted(d[i,j] for j in films)[4])
                b = float(sorted(d[i,j] for j in porous)[4])
                key = setting,str(f),str(c),method,str(i)
                distances[key] = dict(role="cal" if i in cal else "test",film_d5=a,porous_d5=b)
                scores[i] = a/max(b,1e-12)
                votes[i] = int(b<a)
            for i in test:
                num = sum(scores[j]>=scores[i] for j in cal)
                parts[setting,f,i,method].append((num,len(cal),votes[i]))
    original = {("paired",int(r["id"])):(Fraction(r["pooled"]),int(r["p025"]))
                for r in table(HERE/"results/decisions.csv")
                if r["method"]=="ratio" and r["offset"]=="0"}
    original.update({("calendar",int(r["id"])):(Fraction(r["rank"]),int(r["flag"]))
                     for r in table(HERE/"forward/decisions.csv")
                     if r["method"]=="ratio" and r["setting"]=="calendar"})
    for setting,f,i in sorted({key[:3] for key in parts}):
        ranks = {}
        for method in arrays:
            triples = parts[setting,f,i,method]
            require(len(triples)==3,"Incomplete rotation")
            ranks[method] = Fraction(1+sum(a for a,b,v in triples),1+sum(b for a,b,v in triples))
        n = sum(v for a,b,v in parts[setting,f,i,"texture"])
        t,l = (int(ranks[k]<=Fraction(1,40)) for k in ("texture","lbp"))
        require(original.pop((setting,i))==(ranks["texture"],t),"Original ratio mismatch")
        decisions[setting,str(f),str(i)] = dict(date=s.data[i]["date"],label=s.data[i]["label"],
            texture_rank=ranks["texture"],lbp_rank=ranks["lbp"],votes=n,
            texture=t,nearer=t*int(n>=2),lbp=l,agreement=t*l)
    require(not original and len(decisions)==559 and len(distances)==4930, "Query count")
    return distances,decisions


def summaries(study, decisions):
    rows = {}
    for name in ("paired","calendar"):
        records = {int(i):r for (setting,f,i),r in decisions.items() if setting==name}
        actual = set(records)
        require(len(actual)==(352 if name=="paired" else 207),"Missing query")
        for method in POLICIES:
            changes = defaultdict(int)
            for i,row in records.items():
                pos = i in study.porous
                old,new = row["texture"],row[method]
                changes["n_pos" if pos else "n_neg"] += 1
                changes["tp" if pos else "fp"] += new
                changes["lost" if pos else "removed_fp"] += int(old>new)
                changes["added" if pos else "added_fp"] += int(old<new)
                changes["hard"] += new*int(i in study.hard)
                changes["july"] += new*int(i in study.july)
            rows[name,method] = dict(changes)
    return rows


def compare(file, fields, expected):
    pending = set(expected)
    header = fields+" "+" ".join(next(iter(expected.values())))
    maximum = 0
    for row in table(file,header):
        key = tuple(row[k] for k in fields.split())
        require(key in pending,f"Unexpected {file.name} key {key}")
        pending.remove(key)
        match(row,expected[key],f"{file.name} {key}")
        if "film_d5" in row:
            for k in ("film_d5","porous_d5"):
                maximum = max(maximum,abs(float(row[k])-expected[key][k]))
    require(not pending, f"Missing {file.name} rows")
    print(file.name,len(expected),"passed",f"max distance error {maximum:.3g}" if maximum else "")


def main(base,cache,root):
    for name,digest in LOCKS.items():
        require(sha256((HERE/name).read_bytes()).hexdigest()==digest,f"Changed {name}")
    study = Study()
    provenance(HERE/"results")
    roles = dict(plans(study))
    check_roles(study,roles)
    texture = inputs(cache)[1]
    x = descriptors(base,sorted(study.data))
    distances,decisions = remeasure(study,roles,{"texture":texture,"lbp":x})
    compare(root/"distances.csv","setting fold cal source id",distances)
    compare(root/"decisions.csv","setting fold id",decisions)
    compare(root/"summary.csv","setting method",summaries(study,decisions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base","cache","guard"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    main(args.base,args.cache,args.guard)
