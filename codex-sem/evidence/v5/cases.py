"""Trace every historical miss and every later error, without refitting any method."""
from pathlib import Path
import csv
from fractions import Fraction
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ARMS = [("texture","rank"), ("local","rank"), ("pyramid","anchor"),
        ("texture","anchor"), ("physical","anchor"), ("minimum","anchor")]


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def build(root, out):
    meta = {int(r["id"]):r for r in read(HERE/"magnification.csv") if r["date"] >= "2015"}
    july = {i for i,r in meta.items() if r["date"] == "2015-07-01"}
    old = {r["path"] for r in read(HERE.parent/"v3/results/july.csv") if int(r["flag"])}
    hard = {i for i in july if meta[i]["path"] not in old}
    historic = {int(r["row"]) for r in read(HERE.parent/"v4/cases.csv") if int(r["persistent"])}
    assert hard == historic and len(hard)==11 and len(july)==50 and len(meta)==207
    ids = sorted(meta, key=lambda i:(meta[i]["date"], i))
    rows = {i:dict(id=i, date=meta[i]["date"], label=meta[i]["label"], hard=int(i in hard),
                   magnification_x=meta[i]["magnification_x"], nm_per_px=meta[i]["nm_per_px"]) for i in ids}
    for method, rule in ARMS:
        folder = root / ("match" if method in ("physical", "minimum") else "results")
        data = [r for r in read(folder/"decisions.csv") if r["setting"]=="calendar" and r["method"]==method]
        records = {int(r["id"]):r for r in data}
        assert len(data)==len(records)==207 and set(records)==set(ids)
        def score(r):
            return -Fraction(r["rank"]) if rule=="rank" else float(r["anchor"])
        film = [score(records[i]) for i in ids if meta[i]["label"]=="films"]
        assert len(film)==136
        calls=set()
        for i in ids:
            r = records[i]
            flag = int(r[rule+"_flag"])
            assert flag == (score(r)>=-Fraction(1,40) if rule=="rank" else score(r)>0)
            key = method+"_"+rule
            rows[i][key] = flag
            rows[i][key+"_value"] = r[rule]
            rows[i][key+"_film_cost"] = (sum(f>=score(r) for f in film)
                                          if meta[i]["label"]=="porous" else "")
            if flag:
                calls.add(i)
        summary, = [r for r in read(folder/"summary.csv") if r["setting"]=="calendar"
                    and r["method"]==method and r["rule"]==rule]
        neg = {i for i in ids if meta[i]["label"]=="films"}
        assert [len(calls&hard),len(calls&july),len(calls-neg),len(calls&neg)] == [
            int(summary[k]) for k in ("hard","july","tp","fp")]
        for sub in (hard,july-hard):
            costs = [rows[i][key+"_film_cost"] for i in sub]
            print(key,len(sub),"hits",len(calls&sub),"median film cost",median(costs),
                  "within 6",sum(n<=6 for n in costs))
    with out.open("x", newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[ids[0]].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows.values())


if __name__ == "__main__":
    build(*map(Path,sys.argv[1:]))
