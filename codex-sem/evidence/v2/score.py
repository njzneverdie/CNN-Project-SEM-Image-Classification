"""Score both predeclared split designs and summarize the cross-fitted predictions."""
import csv
import json
from pathlib import Path
import sys

from fit import HERE, MARKED, digest, indices, inventory, np, save_csv, save_json, sha


def table(path):
    return list(csv.DictReader(path.read_text().splitlines()))


def zscore(img, train, ids):
    x = img.astype(np.float64) / 255
    f = np.stack([x.mean((1, 2)), x.std((1, 2))], axis=1)
    z = (f[ids] - f[train].mean(0)) / f[train].std(0).clip(min=1e-8)
    return (z*z).sum(1)


def distance(query, bank, k):
    # Squared Euclidean distance for unit vectors. Include norms for floating-point drift.
    q, b = query.astype(np.float64), bank.astype(np.float64)
    squared = (q*q).sum(1)[:,None] + (b*b).sum(1) - 2*(q @ b.T)
    return np.sqrt(np.partition(squared, k-1, axis=1)[:,k-1].clip(min=0))


def scores(data, rows, train, ids, errors=None):
    scores = {name:zscore(data[key], train, ids)
              for name,key in [("brightness","wide"),("center","center")]}
    for method, key in [("knn","global_low"),("detail","global_high")]:
        scores[method] = distance(data[key][ids], data[key][train], 5)
    v = data["local"]
    nearest = distance(v[ids].reshape(-1, v.shape[-1]), v[train].reshape(-1, v.shape[-1]), 1)
    local = nearest.reshape(len(ids), 8)
    scores.update(local_mean=local.mean(1),local_max=local.max(1))
    if errors is not None:
        e = np.array([errors[rows[i]["path"]] for i in ids])
        scores.update(ae_mean=e.mean(1),ae_max=e.max(1))
    return scores


def metrics(labels, days, scores, flags):
    y = labels == "porous"
    gap = scores[y,None] - scores[~y]
    wins = (gap > 0) + 0.5*(gap == 0)
    day_auc = np.mean([wins[np.ix_(days[y]==p,days[~y]==n)].mean()
                       for p in np.unique(days[y]) for n in np.unique(days[~y])])
    cuts = np.unique(scores)
    flagged = scores[None,:] >= cuts[:,None]
    within = flagged[:,~y].mean(1) <= .05
    recall_at_5 = flagged[within][:,y].mean(1).max(initial=0)
    return dict(auc=wins.mean(),day_auc=day_auc,recall_at_5=recall_at_5,
                tp=int(flags[y].sum()),fp=int(flags[~y].sum()),
                tn=int((~flags[~y]).sum()),fn=int((~flags[y]).sum()))


def main(cache, folder):
    with np.load(cache) as arrays:
        data = dict(arrays)
    rows = inventory(data)
    design = json.loads((folder/"design.json").read_text())
    if design["features"] != {k:sha(v.tobytes()) for k,v in data.items()}:
        raise ValueError("Feature mismatch")
    splits = table(folder/"splits.csv")
    errors = table(folder/"tiles.csv")
    failures, predictions, folds, sensitivity, cutoffs = [], [], [], [], []
    for scheme in ["date","image"]:
        split = [dict(r,fold=int(r["fold"])) for r in splits if r["scheme"] == scheme]
        for f in range(4):
            ix = indices(rows,split,f)
            outputs = {}
            for role in ["cal","test"]:
                ae = None
                if scheme == "date":
                    ae = {r["path"]:[float(r["left"]),float(r["right"])] for r in errors
                          if int(r["fold"])==f and r["role"]==role}
                outputs[role] = scores(data,rows,ix["train"],ix[role],ae)
            for method, s in outputs["test"].items():
                tags = dict(scheme=scheme,fold=f,method=method)
                c = outputs["cal"][method]
                # Only calibration films set the cutoff. A tie never breaks in favor of flagging.
                rank = 1 + (c[:,None] >= s).sum(0)
                p = rank/(len(c)+1)
                flags = rank*20 <= len(c)+1
                k = (len(c)+1)//20
                cutoff = float(np.sort(c)[-k]) if k else float("inf")
                if not np.array_equal(flags, s > cutoff):
                    raise ValueError("Rank rule and threshold disagree")
                cutoffs.append(dict(**tags,n_cal=len(c),cutoff=cutoff))
                for role in ["cal","test"]:
                    for j,i in enumerate(ix[role]):
                        r = rows[i]
                        predictions.append(dict(**tags,role=role,path=r["path"],label=r["label"],
                              score=outputs[role][method][j],p=p[j] if role=="test" else "",
                              flag=int(flags[j]) if role=="test" else ""))
                test = [rows[i] for i in ix["test"]]
                labels,days = (np.array([r[key] for r in test]) for key in ["label","date"])
                folds.append(dict(**tags,**metrics(labels,days,s,flags)))
                if scheme == "date":
                    keep = np.array([Path(r["path"]).name != MARKED for r in test])
                    sensitivity.append(dict(**tags,**metrics(labels[keep],days[keep],s[keep],flags[keep])))
                    if method == "knn":
                        missed = np.flatnonzero((labels=="porous") & ~flags)
                        if len(missed):
                            j = min(missed,key=lambda i:(s[i],test[i]["path"]))
                            failures.append(dict(fold=f,date=days[j],path=test[j]["path"],
                                                 score=float(s[j]),p=float(p[j]),cutoff=cutoff))
    for name, recs in [("folds",folds),("predictions",predictions),("cutoffs",cutoffs),
                       ("without_marked",sensitivity)]:
        save_csv(folder/(name+".csv"),recs)
    save_json(folder/"failures.json",failures)
    summary = []
    for scheme,method in dict.fromkeys((r["scheme"],r["method"]) for r in folds):
        data_rows = [r for r in folds if r["scheme"]==scheme and r["method"]==method]
        avg = {k:float(np.mean([r[k] for r in data_rows])) for k in ["auc","day_auc","recall_at_5"]}
        total = {k:sum(r[k] for r in data_rows) for k in ["tp","fp","tn","fn"]}
        summary.append(dict(scheme=scheme,method=method,**avg,**total))
    save_csv(folder/"summary.csv",summary)
    files = [HERE/"score.py",*(folder/name for name in
             ["epochs.csv","models.csv","tiles.csv","design.json","predictions.csv","folds.csv",
              "cutoffs.csv","without_marked.csv","failures.json","summary.csv"])]
    save_json(folder/"outputs.json",{p.name:digest(p) for p in files})


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
