"""Check provenance, cross-fold reporting and prespecified failures after verify.py."""
from pathlib import Path
import csv
import hashlib
import json
import math
import statistics
import sys

from verify import check, metrics, near

HERE = Path(__file__).resolve().parent


def main(root):
    def objects(name):
        return json.loads((root/name).read_text())

    def rows(name):
        return list(csv.DictReader((root/name).read_text().splitlines()))

    def key(r):
        return r["scheme"], r["fold"], r["method"]

    design = objects("design.json")
    for files in [design["sha256"], objects("outputs.json")]:
        for name, expected in files.items():
            if name in ("manifest.csv","run.py"):
                path = HERE.parent/"results"/name if name=="manifest.csv" else HERE.parent/name
            else:
                path = HERE/name if name.endswith((".py",".md")) or name=="dates.csv" else root/name
            check(hashlib.sha256(path.read_bytes()).hexdigest()==expected, f"Changed {path.name}")
    folds = rows("folds.csv")
    outline = rows("summary.csv")
    remaining = {(r["scheme"],r["method"]) for r in folds}
    for r in outline:
        pair = r["scheme"],r["method"]
        remaining.remove(pair)
        values = [f for f in folds if (f["scheme"],f["method"])==pair]
        for k in ("auc","day_auc","recall_at_5"):
            near(r[k], statistics.mean(float(f[k]) for f in values), k)
        for k in ("tp","fp","tn","fn"):
            check(int(r[k]) == sum(int(f[k]) for f in values), k)
    check(not remaining, "Missing summaries")
    predictions = rows("predictions.csv")
    days = {r["path"]:r["date"] for r in rows("splits.csv")}
    failures = []
    sensitivity = {key(r):r for r in rows("without_marked.csv")}
    for c in rows("cutoffs.csv"):
        batch = [r for r in predictions if key(r)==key(c)]
        cal = sorted(float(r["score"]) for r in batch if r["role"]=="cal")
        cutoff = cal[-((len(cal)+1)//20)]
        near(c["cutoff"],cutoff,"cutoff")
        test = [dict(r,flag=int(r["flag"]),score=float(r["score"]),date=days[r["path"]])
                for r in batch if r["role"]=="test"]
        check(all(r["flag"]==(r["score"]>cutoff) for r in test),"Threshold consistency")
        if c["scheme"]!="date":
            continue
        unmarked = [r for r in test if not r["path"].endswith("L0_cb76311080eae373b4efd07e317a7543.jpg")]
        reported = sensitivity.pop(key(c))
        for k,v in metrics(unmarked).items():
            near(reported[k],v,k)
        if c["method"]=="knn":
            misses = [r for r in test if r["label"]=="porous" and not r["flag"]]
            if misses:
                r = min(misses,key=lambda r:(r["score"],r["path"]))
                failures.append(dict(fold=int(c["fold"]),date=r["date"],path=r["path"],
                                     score=r["score"],p=float(r["p"]),cutoff=cutoff))
    check(not sensitivity and failures==objects("failures.json"), "Miss or sensitivity mismatch")
    print("Verified file digests, summaries, thresholds, green-frame exclusion and misses.")


if __name__=="__main__":
    main(Path(sys.argv[1]))
