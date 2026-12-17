"""SEM-06 calendar study. Reuse the frozen, parent-linked SEM-05 features."""
import csv
import json
import os
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v5"))
# evaluate imports the frozen SEM-04 study module.
from evaluate import inputs, early_late, digest, distances, fifth
from study import save

METHODS = ("texture", "pyramid", "tile_quartile", "tile_mean", "tile_max",
           "early", "middle", "late", "centered", "day_axis")
REDUCED = ("texture", "tile_quartile")
LOCK = "dfaa3d72adc9e5e06b3527416f6139f821bd223a8ffd1988b49d9a86a699e727"


def require(ok, note):
    if not ok:
        raise ValueError(note)


def table(file):
    with file.open() as fp:
        return list(csv.DictReader(fp))


def unit(x):
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    require(np.all(lengths > 0), "Cannot normalize a zero vector")
    return x / lengths


def load_data(base, zoom, supplemental):
    require(digest(HERE/"PROTOCOL.md") == LOCK, "Unrecognized protocol")
    source = HERE.parent/"v5"
    meta, features, july, hard, design = inputs(base, source/"contrast.csv", zoom/"features.npz")
    old = json.loads((source/"results/design.json").read_text())
    require(design["features"] == old["features"], "SEM-05 feature mismatch")
    for name, expected in old["outputs"].items():
        require(digest(source/"results"/name) == expected, name)
    ids = np.array(sorted(meta))
    raw = features["texture"]
    for name, left, right in (("early",0,576), ("middle",576,2112), ("late",2112,6208)):
        x = np.full((len(raw),right-left), np.nan)
        x[ids] = unit(raw[ids,left:right])
        features[name] = x
    if supplemental:
        return meta, features, july, hard, ids, None, {}
    tiles = np.empty((len(ids),16,6208), dtype=np.float64)
    locks = {}
    for start in range(0,len(ids),12):
        chunk = ids[start:start+12]
        file = zoom/f"level4-{start:03}.npz"
        with np.load(file,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["ids"],chunk)
            block = z["tiles"]
            require(block.shape == (len(chunk),16,6208), "Tile count")
            fingerprint = sha256(block.tobytes()).hexdigest()
            require(fingerprint == str(z["sha"]), "Changed tile batch")
            locks[file.name] = fingerprint
            tiles[start:start+len(chunk)] = block
    np.testing.assert_allclose(np.linalg.norm(tiles,axis=-1),1,atol=1e-6,rtol=0)
    with np.load(zoom/"features.npz",allow_pickle=False) as z:
        np.testing.assert_allclose(unit(tiles.mean(axis=1)),z["level4"],atol=1e-12,rtol=0)
    return meta, features, july, hard, ids, tiles, locks


def tile_bank(ids, tiles, history):
    # Pure distances only. No label, cohort statistics or test-test similarities.
    source = tiles[np.searchsorted(ids,history)].reshape(-1,6208)
    squared = (source*source).sum(1)
    bank = np.full((472,16,472), np.nan)
    for start in range(0,len(ids),12):
        batch = ids[start:start+12]
        q = tiles[start:start+len(batch)].reshape(-1,6208)
        d2 = (q*q).sum(1)[:,None] + squared - 2*(q@source.T)
        near = np.sqrt(np.maximum(d2,0)).reshape(len(batch),16,len(history),16).min(axis=3)
        bank[batch[:,None],:,history] = near.transpose(0,2,1)
    return bank


def day_center(a, bank, meta):
    by_day = defaultdict(list)
    for i in bank:
        by_day[meta[i]["date"]].append(i)
    return np.mean([a[group].mean(axis=0) for _,group in sorted(by_day.items())],axis=0)


def score(meta, x, tile, neg, pos, q, methods):
    require(not set(q)&(set(neg)|set(pos)) and len(neg)>=5 and len(pos)>=5, "Illegal reference")
    for column in ("date","group"):
        require(not {meta[i][column] for i in q} & {meta[i][column] for i in np.r_[neg,pos]},
                "Query day or connected field in reference bank")
    values = {}
    for name in ("texture","pyramid","early","middle","late"):
        if name in methods:
            a = x[name]
            df,dp = (fifth(distances(a[q],a[b])) for b in (neg,pos))
            values[name] = np.log(df/dp)
    parents = tile[q]
    df,dp = (np.partition(parents[:,:,b],4,axis=2)[:,:,4] for b in (neg,pos))
    ratios = np.log(df/dp)
    values["tile_quartile"] = np.sort(ratios,axis=1)[:,-4]
    if "tile_mean" in methods:
        values["tile_mean"] = ratios.mean(axis=1)
        values["tile_max"] = ratios.max(axis=1)
        a = x["texture"]
        f,p = (day_center(a,b,meta) for b in (neg,pos))
        mid = (f+p)/2
        queries = a[q]-mid
        values["day_axis"] = queries@unit(p-f)
        df,dp = (fifth(distances(unit(queries),unit(a[b]-mid))) for b in (neg,pos))
        values["centered"] = np.log(df/dp)
    require(set(values)==set(methods) and np.isfinite(list(values.values())).all(),"Invalid scores")
    return values


def roc(scores, positive):
    groups = defaultdict(lambda:[0,0])
    for i,v in scores.items():
        groups[v][int(i not in positive)] += 1
    npos,nneg = len(positive),len(scores)-len(positive)
    curve = [(0,0)]
    for k in sorted(groups,reverse=True):
        tp,fp = curve[-1]
        p,n = groups[k]
        curve.append((tp+p,fp+n))
    auc,partial = 0.,0.
    for (p0,n0),(p1,n1) in zip(curve,curve[1:]):
        if n1==n0:
            continue
        auc += (p0+p1)/2*(n1-n0)
        width = max(0.,min(n1,nneg*.05)-n0)
        partial += width*(p0+(p1-p0)*width/(n1-n0)/2)
    ceiling = max(t for t,f in curve if f*20<nneg)
    return curve,auc/(npos*nneg),partial/(npos*nneg*.05),ceiling


def study(base,zoom,out,supplemental=False):
    if supplemental:
        import tail
        tail.self_test()
    require(not out.exists(),"Provide a new output directory")
    meta,x,july,hard,ids,tiles,tile_locks = load_data(base,zoom,supplemental)
    folds = list(early_late(meta))
    test = folds[0][-1]
    history = np.setdiff1d(ids,test)
    tile = None if supplemental else tile_bank(ids,tiles,history)
    del tiles
    positives = {i for i in test if meta[i]["label"]=="porous"}
    negatives = set(test)-positives
    by_day = defaultdict(set)
    for i in test:
        by_day[meta[i]["date"]].add(i)
    omissions = sorted({meta[i]["date"] for i in history if meta[i]["label"]=="films"})
    controls = {(r["method"],int(r["id"])):r for r in table(HERE/"../v5/results/decisions.csv")
                if r["setting"]=="calendar" and r["method"] in ("texture","pyramid")}
    baseline = {i for i in test if int(controls["texture",i]["anchor_flag"])}
    require(len(baseline&positives)==26 and len(baseline&negatives)==3,"Control")
    tables = defaultdict(list)
    skipped = []
    for omitted in ["none"]+omissions:
        methods = tail.METHODS if supplemental else (METHODS if omitted=="none" else REDUCED)
        if any(all(meta[i]["date"]==omitted for i in cal) for _,_,_,cal,_ in folds):
            skipped.append(omitted)
            continue
        margins = defaultdict(list)
        for c,f,p,cal,t in folds:
            np.testing.assert_array_equal(t,test)
            f,cal = (np.array([i for i in group if meta[i]["date"]!=omitted]) for group in (f,cal))
            def calculate(pos, queries, excluded):
                if supplemental:
                    k = dict(omitted=omitted,cal=c,excluded=excluded)
                    return tail.fit(meta,x["texture"],f,pos,queries,k,tables)
                return score(meta,x,tile,f,pos,queries,methods)
            scores = calculate(p,np.r_[cal,test],"none")
            positive_scores = {m:np.empty(len(p)) for m in methods}
            day_masks = [np.array([meta[i]["date"]==d for i in p])
                         for d in sorted({meta[i]["date"] for i in p})]
            require(len(day_masks)==2,"Both positive source days needed")
            for mask in day_masks:
                held = calculate(p[~mask],p[mask],meta[p[mask][0]]["date"])
                for m in methods:
                    positive_scores[m][mask] = held[m]
            for m in methods:
                key = dict(omitted=omitted,method=m,cal=c)
                z = positive_scores[m]
                a,b = scores[m][:len(cal)],scores[m][len(cal):]
                for role,idx,v in (("porous",p,z),("cal",cal,a),("test",test,b)):
                    tables["components"].extend(dict(**key,role=role,id=i,score=s)
                                                for i,s in zip(idx,v,strict=True))
                q25,q75,q95 = np.percentile(a,[25,75,95])
                positive = np.mean([np.median(z[mask]) for mask in day_masks])
                cutoff = q95+max(0,positive-q95)/2
                iqr = max(q75-q25,1e-12)
                tables["calibration"].append(dict(**key,n=len(cal),q25=q25,q75=q75,q95=q95,
                                                  positive=positive,cutoff=cutoff,iqr=iqr))
                margins[m].append((b-cutoff)/iqr)
        for m in methods:
            key = dict(omitted=omitted,method=m)
            final = dict(zip(test,np.median(margins[m],axis=0),strict=True))
            calls = {i for i,v in final.items() if v>0}
            for i,v in final.items():
                if omitted=="none" and (m,i) in controls:
                    r = controls[m,i]
                    require(abs(v-float(r["anchor"]))<1e-10 and int(r["anchor_flag"])==(i in calls),
                            "Historical anchor mismatch")
                tables["decisions"].append(dict(**key,id=i,margin=v,flag=int(i in calls)))
            rates = []
            for day,group in sorted(by_day.items()):
                label, = {meta[i]["label"] for i in group}
                count = len(group&calls)
                tables["days"].append(dict(**key,date=day,label=label,n=len(group),flagged=count))
                if label=="films":
                    rates.append(count/len(group))
            curve,auc,pauc,ceiling = roc(final,positives)
            tables["roc"].extend(dict(**key,tp=tp,fp=fp) for tp,fp in curve)
            tp,fp = len(calls&positives),len(calls&negatives)
            added,removed = calls-baseline,baseline-calls
            tables["summary"].append(dict(**key,tp=tp,fp=fp,tn=len(negatives)-fp,fn=len(positives)-tp,
                 hard=len(calls&hard),july=len(calls&july),gained=len(added&positives),lost=len(removed&positives),
                 new_fp=len(added&negatives),removed_fp=len(removed&negatives),worst_fpr=max(rates),
                 day_fpr=float(np.mean(rates)),auc=auc,pauc=pauc,ceiling=ceiling,all_days=int(max(rates)<.05),
                 success=int(tp>=40 and fp<=6)))
    require(skipped==["2013-09-30"] and len(tables["summary"])==(16 if supplemental else 24),"Source omissions")
    out.mkdir(parents=True,exist_ok=False)
    for name,rows in tables.items():
        save(out/(name+".csv"),rows)
    names = ["PROTOCOL.md","compare.py","../v4/study.py","../v4/forward.py","../v4/forward/roles.csv",
             "../v5/zoom.py","../v5/evaluate.py","../v5/results/design.json","../v5/results/decisions.csv",
             "../v3/results/july.csv","../results/manifest.csv","../v2/results/splits.csv","../v2/results/links.csv"]
    if supplemental:
        names.extend(["TAIL_PLAN.md","tail.py"])
    design = dict(inputs={name:digest(HERE/name) for name in names},tiles=tile_locks,
                  outputs={file.name:digest(file) for file in sorted(out.glob("*.csv"))},
                  unavailable=skipped,primary="upper_tail" if supplemental else "tile_quartile")
    (out/"design.json").write_text(json.dumps(design,indent=2,sort_keys=True)+"\n")
    print("Saved", {k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base","zoom","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--tail",action="store_true")
    args = parser.parse_args()
    study(args.base,args.zoom,args.output,args.tail)
