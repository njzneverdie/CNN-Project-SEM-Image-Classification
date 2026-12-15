"""Descriptive SEM-04 calendar ranking audit. No threshold fitting or SEM-05 inputs."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SOURCE = {
    "results/manifest.csv": "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    "v2/results/splits.csv": "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    "v3/results/july.csv": "755bf0a8383d0cf59fbebaaaefce62da55d6c8d4df4ecfeee50a9d7b83e6930c",
    "v4/forward/roles.csv": "2408c00a80c9639a249f63bfec66a8e0bf0768d756dd829dec4be852c220c890",
    "v4/forward/scores.csv": "bf92ff8c525fed87107253880d74588f5389e1de41611164a3a46fba5cd52834",
    "v4/forward/decisions.csv": "9997a9756667809d44b9e1fc9d0aa1aeba8ad019a1d70bfeb83604190526a34e",
    "v4/forward/days.csv": "68b877f354b5125b846233ff53b3db0488674da499d0e092571bc4ce848142b9",
    "v4/forward/summary.csv": "3f814955f1e235271bbf70ce5e80c1895372edff823d446b88295620924e26b2",
}
METHODS = ("raw5", "relative", "texture_ridge", "ratio")
ROTATIONS = range(3)
LIMIT = 6
TARGET = 40


def check(condition, issue):
    if not condition:
        raise ValueError(issue)


def rows(name):
    data = (ROOT/name).read_bytes()
    check(sha256(data).hexdigest() == SOURCE[name], f"Unexpected source: {name}")
    return list(csv.DictReader(data.decode().splitlines(), strict=True))


def calendar(name):
    return [r for r in rows("v4/forward/"+name+".csv") if r["setting"] == "calendar"]


def sources():
    ids = {r["path"]: i for i,r in enumerate(rows("results/manifest.csv"))}
    fields = {ids[r["path"]]: r for r in rows("v2/results/splits.csv") if r["scheme"] == "date"}
    july = Counter()
    for r in rows("v3/results/july.csv"):
        july[ids[r["path"]]] += int(r["flag"])
    hard = {i for i,n in july.items() if n == 0}
    test = {i for i,r in fields.items() if r["date"] >= "2015-01-01"}
    pos = {i for i in test if fields[i]["label"] == "porous"}
    neg = test - pos
    check(len(fields) == 352 and (len(pos),len(neg)) == (71,136), "Calendar roster")
    check(set(july) == {i for i in pos if fields[i]["date"] == "2015-07-01"} and
          len(july) == 50 and len(hard) == 11, "Hard cases")
    by_day = defaultdict(set)
    for i in test:
        by_day[fields[i]["date"]].add(i)
    check(len(by_day) == 8 and all(day <= pos or day <= neg for day in by_day.values()),
          "Unexpected target dates")
    roles, scores = [{} for _ in ROTATIONS], [{} for _ in ROTATIONS]
    for r in calendar("roles"):
        j,i = int(r["cal"]),int(r["id"])
        check(r["fold"] == "0" and j in ROTATIONS and i not in roles[j], "Role index")
        check(all(r[k] == fields[i][k] for k in ("label","date")), "Role metadata")
        check(r["role"] in ({"test"} if i in test else
              {"cal","films"} if r["label"] == "films" else {"porous"}), "Role leak")
        roles[j][i] = r["role"]
    cal = [{i for i,v in role.items() if v == "cal"} for role in roles]
    check([len(c) for c in cal] == [35,30,30] and len(set.union(*cal)) == 95, "Calibration sets")
    for role in roles:
        check(set(role) == set(fields), "Role inventory")
        for k in ("date","group"):
            seen = {}
            for i,v in role.items():
                check(seen.setdefault(fields[i][k],v) == v, "Mixed date or group")
    for r in calendar("scores"):
        j,i = int(r["cal"]),int(r["id"])
        check(j in ROTATIONS and i not in scores[j] and roles[j][i] == r["role"], "Score roster")
        scores[j][i] = {m:float(r[m]) for m in METHODS}
        check(all(isfinite(v) for v in scores[j][i].values()), "Nonfinite value")
    check(all(set(scores[j]) == test | cal[j] for j in ROTATIONS), "Score inventory")
    old = {(r["method"],int(r["id"])): r for r in calendar("decisions")}
    check(len(old) == 4*len(test), "Decision inventory")
    return fields,pos,neg,hard,by_day,cal,scores,old


def cost_and_ceiling(score,pos,neg,budget,target):
    # Tied groups enter together. A positive costs all films strictly ahead plus tied films.
    costs = {i:sum(score[j] >= score[i] for j in neg) for i in pos}
    best = {i for i,v in costs.items() if v <= budget}
    required = sorted(costs.values())[target-1]
    ties = sum(score[i] == score[j] for i in pos for j in neg)
    wins = len(pos)*len(neg) - sum(costs.values())
    # Independent cross-check using a descending score histogram.
    hist = defaultdict(lambda:[set(),0])
    for i in pos:
        hist[score[i]][0].add(i)
    for j in neg:
        hist[score[j]][1] += 1
    hits = set()
    accepted = set()
    needed = None
    losses = equal = fp = used = 0
    for z in sorted(hist,reverse=True):
        group,n = hist[z]
        losses += fp*len(group)
        equal += n*len(group)
        fp += n
        hits.update(group)
        if fp <= budget and group:
            used = fp
            accepted = hits.copy()
        if len(hits) >= target and needed is None:
            needed = fp
    check(best == accepted and required == needed and equal == ties and
          losses+ties+wins == len(pos)*len(neg), "Tied-block reconstruction failed")
    return costs,best,used,required,wins,ties


def tests():
    # Two positives tied at the boundary with one negative. No fractional decisions.
    scores = {1:2,2:2,3:0,4:2,5:1}
    check(cost_and_ceiling(scores,{1,2,3},{4,5},0,2)[1:] == (set(),0,1,2,2), "Tie exclusion")
    check(cost_and_ceiling(scores,{1,2,3},{4,5},1,2)[1:] == ({1,2},1,1,2,2), "Tie inclusion")
    s = {1:Fraction(-2,10),2:Fraction(-1,5),3:Fraction(-3,10)}
    check(cost_and_ceiling(s,{1},{2,3},0,1)[1:] == (set(),0,1,1,1), "Exact ranks")
    check(cost_and_ceiling({1:0,2:0},{1},{2},0,1)[1:] == (set(),0,1,0,1), "All tied")
    check(cost_and_ceiling({1:1,2:0},{1},{2},0,1)[1:] == ({1},0,0,1,0), "Perfect separation")


def audit():
    fields,pos,neg,hard,days,cal,scores,old = sources()
    summaries,daily,rotations,items,pairs = [],[],[],[],[]
    old_totals = {r["method"]:r for r in calendar("summary")}
    old_days = {(r["method"],r["date"]):r for r in calendar("days")}
    test = sorted(pos|neg)
    for method in METHODS:
        source = [sorted(scores[j][i][method] for i in cal[j]) for j in ROTATIONS]
        values = {i:[scores[j][i][method] for j in ROTATIONS] for i in test}
        exceed,pooled,previous,mid,flags = {},{},{},{},set()
        for i,v in values.items():
            b = [sum(z >= u for z in a) for u,a in zip(v,source)]
            exceed[i] = b
            pooled[i] = Fraction(1+sum(b),96)
            singles = [Fraction(1+n,1+len(a)) for n,a in zip(b,source)]
            previous[i] = median(singles) if method == "raw5" else pooled[i]
            mid[i] = median(v)
            flag = previous[i] <= Fraction(1,20 if method == "raw5" else 40)
            row = old[method,i]
            check(Fraction(row["rank"]) == previous[i] and int(row["flag"]) == flag and
                  row["label"] == fields[i]["label"] and row["date"] == fields[i]["date"],
                  "Mismatch against SEM-04 decisions")
            if flag:
                flags.add(i)
        r = old_totals[method]
        check([int(r[k]) for k in ("tp","fp","hard")] ==
              [len(g&flags) for g in (pos,neg,hard)], "SEM-04 counts")
        for d,group in days.items():
            check(int(old_days[method,d]["flagged"]) == len(group&flags), "SEM-04 day count")
        extreme = {i for i in test if pooled[i] == Fraction(1,96)}
        for j,a in enumerate(source):
            above = {i for i in test if exceed[i][j] == 0}
            check(above == {i for i in test if values[i][j] > max(a)}, "Rotation extremes")
            rotations.append(dict(method=method,rotation=j,n_cal=len(a),
                cal_dates="|".join(sorted({fields[i]["date"] for i in cal[j]})),
                cal_min=min(a),cal_median=median(a),cal_max=max(a),
                porous_median=median(values[i][j] for i in pos),
                film_median=median(values[i][j] for i in neg),
                porous_above_max=len(above&pos),film_above_max=len(above&neg)))
        orders = {"historical":{i:-v for i,v in previous.items()},
                  "pooled":{i:-v for i,v in pooled.items()},"native_median":mid}
        for j in ROTATIONS:
            orders["native_"+str(j)] = {i:v[j] for i,v in values.items()}
        for key in ("historical","pooled"):
            ordering = orders[key]
            def direction(x,y):
                return "win" if x > y else "tie" if x == y else "loss"
            for block in ("all","pooled_floor"):
                positives,negatives = (pos,neg) if block == "all" else (pos&extreme,neg&extreme)
                changes = Counter((direction(ordering[i],ordering[j]),direction(mid[i],mid[j]))
                                  for i in positives for j in negatives)
                for was in ("win","tie","loss"):
                    pairs.append(dict(method=method,ordering=key,subset=block,old_pair=was,
                        native_win=changes[was,"win"],native_tie=changes[was,"tie"],
                        native_loss=changes[was,"loss"]))
        minimum = {}
        for key,z in orders.items():
            costs,best,used,required,wins,ties = cost_and_ceiling(z,pos,neg,LIMIT,TARGET)
            minimum[key] = costs
            # Smallest attainable rank and largest observed score may refer to different groups.
            top = {i for i in test if z[i] == max(z.values())}
            frontier = {i for i in neg if best and z[i] >= min(z[k] for k in best)}
            check(len(frontier) == used, "Frontier film count")
            summaries.append(dict(method=method,ordering=key,unique=len(set(z.values())),
                 best_observed_pos=len(top&pos),best_observed_neg=len(top&neg),
                 pair_wins=wins,pair_ties=ties,auc=(wins+ties/2)/(len(pos)*len(neg)),
                 max_tp_at_6=len(best),min_fp_for_max_tp=used,hard_at_6=len(hard&best),
                 july_at_6=sum(fields[i]["date"]=="2015-07-01" for i in best),
                 min_fp_for_40=required))
            for d,g in sorted(days.items()):
                daily.append(dict(method=method,ordering=key,date=d,label=fields[min(g)]["label"],
                    n=len(g),old_flags=len(g&flags),pooled_floor=len(g&extreme),
                    highest_observed_group=len(g&top),at_global_frontier=len(g&(best|frontier)),
                    native_median_of_medians=median(mid[i] for i in g),
                    **{f"above_cal_max_{j}":sum(exceed[i][j]==0 for i in g) for j in ROTATIONS}))
        for i in test:
            items.append(dict(method=method,id=i,date=fields[i]["date"],label=fields[i]["label"],
                hard=int(i in hard),old_rank=previous[i],old_flag=int(i in flags),pooled=pooled[i],
                native_median=mid[i],**{f"native_{j}":values[i][j] for j in ROTATIONS},
                **{f"exceed_{j}":exceed[i][j] for j in ROTATIONS},
                **{"cost_"+k:cost.get(i,"") for k,cost in minimum.items()}))
    return {"saturation.csv":summaries,"saturation_days.csv":daily,
            "saturation_rotations.csv":rotations,"saturation_cases.csv":items,
            "saturation_pairs.csv":pairs}


def main(output):
    tests()
    tables = audit()
    output.mkdir(parents=True,exist_ok=True)
    for name in tables:
        if (output/name).exists():
            raise FileExistsError(output/name)
    for name,data in tables.items():
        with (output/name).open("x",newline="") as out:
            writer = csv.DictWriter(out,fieldnames=list(data[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(name,len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
