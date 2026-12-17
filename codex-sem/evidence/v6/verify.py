"""Offline SEM-06 audit. Verify sealed per-image scores without the model or NumPy."""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
TOL = 1e-9
LOCKS = {
    "v6/PROTOCOL.md": "dfaa3d72adc9e5e06b3527416f6139f821bd223a8ffd1988b49d9a86a699e727",
    "results/manifest.csv": "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    "v2/results/splits.csv": "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    "v2/results/links.csv": "ba70f2831eaa941703190c438fd62fb749e5e42559a143a5077b02da1c2592b1",
    "v3/results/july.csv": "755bf0a8383d0cf59fbebaaaefce62da55d6c8d4df4ecfeee50a9d7b83e6930c",
    "v4/forward/roles.csv": "2408c00a80c9639a249f63bfec66a8e0bf0768d756dd829dec4be852c220c890",
    "v5/results/components.csv": "47d23ffec4834ea737359486b595a2a15ee875f12fc9d174dbf35b5a0504c254",
    "v5/results/decisions.csv": "80845e6899d4fd02f3fce7ff374fdfa7db997fe0e7cdc5a42508615fa3b422ee",
    "v5/days/changes.csv": "41a5f2691c182b5ab49072bcbd6d9fb1c25d3683ac924d4899427981a434225e",
}
METHODS = "texture pyramid tile_quartile tile_mean tile_max early middle late centered day_axis".split()
HEADERS = {
    "components": "cal role id score",
    "calibration": "cal n q25 q75 q95 positive cutoff iqr",
    "decisions": "id margin flag",
    "days": "date label n flagged",
    "roc": "tp fp",
    "summary": "tp fp tn fn hard july gained lost new_fp removed_fp worst_fpr day_fpr auc pauc ceiling all_days success",
}


def check(ok, text):
    if not ok:
        raise ValueError(text)


def number(value):
    result = float(value)
    check(isfinite(result), "Nonfinite value")
    return result


def close(actual, expected, context):
    check(abs(number(actual) - float(expected)) <= TOL, f"{context}: {actual} vs {expected}")


def read(path, header=None):
    with path.open(encoding="utf8", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        if header:
            check(rows.fieldnames == header.split(), f"Unexpected header in {path}")
        for row in rows:
            check(None not in row and all(v is not None and v != "" for v in row.values()),
                  f"Missing or extra fields at {path}:{rows.line_num}")
            yield row


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate_hashes(root, tail):
    design = json.loads((root / "design.json").read_text())
    inputs = design["inputs"]
    required = {"PROTOCOL.md","compare.py","../v4/study.py","../v4/forward.py","../v4/forward/roles.csv",
                "../v5/zoom.py","../v5/evaluate.py","../v5/results/design.json","../v5/results/decisions.csv",
                "../v3/results/july.csv","../results/manifest.csv","../v2/results/splits.csv","../v2/results/links.csv"}
    if tail:
        required.update(("TAIL_PLAN.md","tail.py"))
        check(digest(HERE/"TAIL_PLAN.md")=="4f1c13c704a36ee0ff52dd1a3879c92b65bc5766615cfc86c31c450c219abb7b",
              "Unexpected supplemental plan")
    check(set(inputs)==required, "Unexpected input roster")
    primary = "upper_tail" if tail else "tile_quartile"
    check(design["primary"]==primary and design["unavailable"]==["2013-09-30"], "Design drift")
    # Hash of 30 individual float32 array fingerprints from both independently rebuilt zoom runs.
    fingerprints = json.dumps(design["tiles"],sort_keys=True).encode()
    check(design["tiles"]=={} if tail else sha256(fingerprints).hexdigest()=="2f515d85731f9215a1a454989571631de91faed657018f4ce70d32b65e9ff0e7",
          "Unknown tile batches")
    for name, expected in inputs.items():
        path = (HERE / name).resolve()
        check(not Path(name).is_absolute() and path.is_relative_to(BASE), "Unexpected input path")
        check(digest(path) == expected, f"Input changed: {name}")
    files = list(HEADERS) + (["fits","weights"] if tail else [])
    expected = {name+".csv": digest(root/(name+".csv")) for name in files}
    check(expected == design["outputs"], "Incomplete or changed exports")
    check(set(expected) == {p.name for p in root.glob("*.csv")}, "Unexpected CSV file")


def history(tail=False):
    for name, h in LOCKS.items():
        check(digest(BASE/name) == h, f"Changed historical file: {name}")
    manifest = list(read(BASE/"results/manifest.csv"))
    ids = {r["path"]: i for i,r in enumerate(manifest)}
    meta = {ids[r["path"]]:r for r in read(BASE/"v2/results/splits.csv") if r["scheme"]=="date"}
    check(len(meta)==352 and len(ids)==472, "Source inventory")
    days = defaultdict(set)
    for i,r in meta.items():
        check(r["label"]==manifest[i]["label"], "Class drift")
        days[r["date"]].add(i)
    check(all(len({meta[i]["label"] for i in g})==1 for g in days.values()), "Mixed day")
    films = {i for i,r in meta.items() if r["date"]<"2015" and r["label"]=="films"}
    pos = {i for i,r in meta.items() if r["date"]<"2015" and r["label"]=="porous"}
    later = set(meta)-films-pos
    test_days = {d:g for d,g in days.items() if d>="2015"}
    source_pos = [g for g in days.values() if g<=pos]
    check((len(films),len(pos),len(later),len(test_days))==(95,50,207,8), "Calendar counts")
    check(sorted(map(len,source_pos))==[9,41], "Two source porous days required")
    film_days = [d for d,g in days.items() if g<=films]
    bins = [set(),set(),set()]
    for day in sorted(film_days,key=lambda d:(-len(days[d]),d)):
        min(bins,key=len).update(days[day])
    check(len(film_days)==8 and list(map(len,bins))==[35,30,30], "Calibration rotation")
    roles = {}
    for r in read(BASE/"v4/forward/roles.csv"):
        if r["setting"]!="calendar":
            continue
        i,j = int(r["id"]),int(r["cal"])
        check((j,i) not in roles and r["fold"]=="0" and r["date"]==meta[i]["date"]
              and r["label"]==meta[i]["label"], "Bad legacy role")
        roles[j,i] = r["role"]
    check(len(roles)==1056, "Missing legacy role")
    for j,c in enumerate(bins):
        grouped = {}
        for role,sub in (("cal",c),("films",films-c),("porous",pos),("test",later)):
            for i in sub:
                check(roles[j,i]==role, "SEM-04 roster does not match")
                for key in ("date","group"):
                    check(grouped.setdefault((key,meta[i][key]),role)==role, "Date or field split")
        for link in read(BASE/"v2/results/links.csv"):
            u,v = int(link["i"]),int(link["j"])
            if u in meta and v in meta:
                check(roles[j,u]==roles[j,v], "Linked pair split")
    july = days["2015-07-01"]
    hard = july - {ids[r["path"]] for r in read(BASE/"v3/results/july.csv") if int(r["flag"])}
    check((len(july),len(hard))==(50,11), "Historical misses")
    plans = {("none",m):bins for m in METHODS}
    skipped = []
    for day in film_days:
        reduced = [c-days[day] for c in bins]
        if not all(reduced):
            skipped.append(day)
        else:
            for m in ("texture","tile_quartile"):
                plans[day,m] = reduced
    check(skipped==["2013-09-30"] and len(plans)==24, "Unavailable rotation")
    old_scores, old_calls = {}, {}
    for r in read(BASE/"v5/results/components.csv"):
        if r["setting"]=="calendar" and r["method"] in ("texture","pyramid"):
            role = "porous" if r["role"]=="positive" else r["role"]
            old_scores[r["method"],int(r["cal"]),role,int(r["id"])] = number(r["score"])
    for r in read(BASE/"v5/results/decisions.csv"):
        if r["setting"]=="calendar" and r["method"] in ("texture","pyramid"):
            old_calls["none",r["method"],int(r["id"])] = (number(r["anchor"]),int(r["anchor_flag"]))
    for r in read(BASE/"v5/days/changes.csv"):
        if r["method"]=="texture" and r["rule"]=="anchor":
            old_calls[r["omitted"],"texture",int(r["id"])] = (number(r["score"]),int(r["flag"]))
    check(len(old_scores)==1732 and len(old_calls)==9*207, "Missing control")
    if tail:
        plans = {(day,name):bins for (day,m),bins in plans.items() if m=="texture"
                 for name in ("all_films","upper_tail")}
        check(len(plans)==16,"Supplemental roster")
    return meta,plans,source_pos,test_days,july,hard,old_scores,old_calls


def percentile(values, percent):
    ordered = sorted(values)
    a, rem = divmod((len(ordered)-1)*percent,100)
    if not rem:
        return ordered[a]
    return ((100-rem)*ordered[a]+rem*ordered[a+1])/100


def curve(scores, pos):
    """Integral in count coordinates, preserving empirical tied groups."""
    groups = defaultdict(Counter)
    for i,z in scores.items():
        groups[z][i in pos] += 1
    points = [(0,0)]
    p,n = len(pos),len(scores)-len(pos)
    end = Fraction(n,20)
    limited = Fraction()
    beats = tp = fp = ceiling = 0
    for z in sorted(groups, reverse=True):
        positive,negative = groups[z][True],groups[z][False]
        # Pairwise full AUROC: earlier positives beat each negative, ties count half.
        beats += (2*tp+positive)*negative
        if fp<end and negative:
            width = min(end-fp,negative)
            limited += width*(tp+Fraction(positive,2*negative)*width)
        tp += positive
        fp += negative
        points.append((tp,fp))
        if 20*fp<n:
            ceiling = tp
    return points, Fraction(beats,2*p*n), limited/(end*p), ceiling


def index(rows, keys):
    mapping = {}
    for row in rows:
        key = tuple(row[k] if k in ("role","date") else int(row[k]) for k in keys.split())
        check(key not in mapping, f"Duplicate {key}")
        mapping[key] = row
    return mapping


def compare(row, expected):
    for key, value in expected.items():
        if isinstance(value,(Fraction,float)):
            close(row[key],value,key)
        else:
            check(row[key]==str(value),f"{key}: {row[key]} vs {value}")


def audit_case(name, table, state):
    meta,plans,source_pos,test_days,july,hard,old_scores,old_calls = state
    omitted,method = name
    test = set.union(*test_days.values())
    pos = {i for i in test if meta[i]["label"]=="porous"}
    neg = test-pos
    check(len(pos)==71 and len(neg)==136, "Unexpected test classes")
    baseline = {i for i in test if old_calls["none","texture",i][1]}
    calibration = index(table["calibration"],"cal")
    check(set(calibration)=={(0,),(1,),(2,)}, "Missing calibration")
    scores = {key:number(r["score"]) for key,r in index(table["components"],"cal role id").items()}
    expected_keys = set()
    z = defaultdict(list)
    for j,c in enumerate(plans[name]):
        for role, group in (("test",test),("cal",c),("porous",set.union(*source_pos))):
            expected_keys.update((j,role,i) for i in group)
        check(expected_keys<=scores.keys(),"Missing component")
        f = [scores[j,"cal",i] for i in c]
        q25,q75,q95 = (percentile(f,b) for b in (25,75,95))
        iqr = max(1e-12,q75-q25)
        anchor = sum(median(scores[j,"porous",i] for i in g) for g in source_pos)/2
        cutoff = (q95+max(q95,anchor))/2
        compare(calibration[j,],dict(n=len(c),q25=q25,q75=q75,q95=q95,positive=anchor,cutoff=cutoff,iqr=iqr))
        for i in test:
            z[i].append((scores[j,"test",i]-cutoff)/iqr)
    check(scores.keys()==expected_keys,"Extra component")
    if omitted=="none" and method in ("texture","pyramid"):
        for key,val in scores.items():
            close(val,old_scores[(method,)+key],"Legacy component")
    decisions = index(table["decisions"],"id")
    check(set(decisions)=={(i,) for i in test},"Missing or foreign query")
    hits = set()
    margins = {}
    for i in test:
        margin = median(z[i])
        flag = int(margin>0)
        record = decisions[i,]
        compare(record,dict(margin=margin,flag=flag))
        actual = number(record["margin"])
        check(int(actual>0)==flag,"Wrong sign")
        if (omitted,method,i) in old_calls:
            old_score,old_flag = old_calls[omitted,method,i]
            close(actual,old_score,"Legacy margin")
            check(flag==old_flag,"Legacy decision")
        if flag:
            hits.add(i)
        margins[i] = actual
    daily = index(table["days"],"date")
    check(set(daily)=={(day,) for day in test_days},"Wrong days")
    rates = []
    for day, group in test_days.items():
        label = meta[min(group)]["label"]
        compare(daily[day,],dict(label=label,n=len(group),flagged=len(hits&group)))
        if label=="films":
            rates.append(Fraction(len(hits&group),len(group)))
    points,auc,pauc,ceiling = curve(margins,pos)
    check([(int(r["tp"]),int(r["fp"])) for r in table["roc"]]==points,"ROC mismatch")
    tp,fp = len(hits&pos),len(hits&neg)
    check((tp,fp) in points,"Operating point missing from ROC")
    check(len(table["summary"])==1,"Summary count")
    gained,lost = hits-baseline,baseline-hits
    compare(table["summary"][0], dict(tp=tp,fp=fp,tn=len(neg)-fp,fn=len(pos)-tp,hard=len(hits&hard),
        july=len(hits&july),gained=len(gained&pos),lost=len(lost&pos),new_fp=len(gained&neg),
        removed_fp=len(lost&neg),worst_fpr=max(rates),day_fpr=sum(rates)/len(rates),
        auc=auc,pauc=pauc,ceiling=ceiling,all_days=int(max(rates)<Fraction(1,20)),
        success=int(tp>=40 and fp<=6)))
    return scores


def cross_checks(all_scores, state, tail=False):
    meta,plans = state[:2]
    # On the rotation where a removed day belonged only to calibration, all
    # remaining component scores have identical banks. Their cutoffs may move.
    for (omit,method), group in all_scores.items():
        if omit=="none":
            continue
        affected, = [j for j,c in enumerate(plans["none",method])
                     if any(meta[i]["date"]==omit for i in c)]
        for key,value in group.items():
            if key[0]==affected:
                close(value,all_scores["none",method][key],"Changed score with identical references")
    if tail:
        return
    # Removing film references only increases (or preserves) the fifth distance
    # for any retained query. This applies to the fourth tile order statistic too.
    for (omit,method), group in all_scores.items():
        if omit!="none":
            for key,value in group.items():
                check(value+TOL>=all_scores["none",method][key],"Film omission reduced log ratio")
    for key,peak in all_scores["none","tile_max"].items():
        fourth = all_scores["none","tile_quartile"][key]
        avg = all_scores["none","tile_mean"][key]
        check(peak+TOL>=fourth and avg<=(3*peak+13*fourth)/16+TOL,"Invalid tile summary bounds")


def trial_tests():
    # All ties, perfect and inverted orderings. With one score, interpolated
    # partial area is 0.025, but no hit is possible below 5% film error.
    check(percentile([0,1,4,8],95)==7.4,"Linear interpolation")
    check(percentile([3],25)==3,"Singleton percentile")
    tied = {i:0 for i in range(207)}
    pos = set(range(71))
    check(curve(tied,pos)==([(0,0),(71,136)],Fraction(1,2),Fraction(1,40),0),"Tied ROC")
    for sign,t in ((1,(1,1,71)),(-1,(0,0,0))):
        check(curve({i:sign*int(i in pos) for i in tied},pos)[1:]==t, "Ordered ROC")
    # Six false positives then a vertical positive step, then one negative.
    alt = {i:(3 if 71<=i<77 else 2 if i<40 else 1 if i==77 else 0) for i in tied}
    check(curve(alt,pos)[3]==40,"Six false positives must pass")
    alt[77] = 2
    check(curve(alt,pos)[3]==0,"A tie at seven must fail")
    check(curve(alt,pos)[2]==Fraction(40*8*8,2*10*10)*Fraction(5,34*71),"Partial tie edge")


def negative_tests(name, table, state):
    trial_tests()
    # Modify only in memory, bypassing the release fingerprints to exercise
    # individual equation and identity checks independently of the CSV locks.
    rejected = 0
    def must_reject(test):
        nonlocal rejected
        try:
            audit_case(name,test,state)
        except ValueError:
            rejected += 1
            return
        raise AssertionError("Unexpected acceptance of damaged "+key)
    for key,cols in HEADERS.items():
        rows = table[key]
        must_reject({**table,key:rows[1:]})
        must_reject({**table,key:rows+[rows[0]]})
        for field in cols.split():
            first = rows[0]
            if field in ("label","role","date"):
                value = "invalid"
            elif field in ("score","q25","q75","q95","positive","cutoff","iqr","margin",
                           "day_fpr","worst_fpr","auc","pauc"):
                value = str(number(first[field])+1e-4)
                must_reject({**table,key:[{**first,field:"nan"}]+rows[1:]})
            else:
                value = str(int(first[field])+1)
            if key=="components" and field=="score":
                # Shifting a non-median source value may have no downstream effect.
                # Move all three copies of a single test query together instead.
                i = next(r["id"] for r in rows if r["role"]=="test")
                damaged = [{**r,"score":str(number(r["score"])+0.1)}
                           if r["role"]=="test" and r["id"]==i else r for r in rows]
                must_reject({**table,key:damaged})
            else:
                must_reject({**table,key:[{**first,field:value}]+rows[1:]})
    print("Boundary checks passed. Rejected",rejected,"internal corruptions.")


def main(root, tests, tail=False):
    state = history(tail)
    plans = state[1]
    validate_hashes(root,tail)
    cases = {k:{n:[] for n in HEADERS} for k in plans}
    counts = Counter()
    for key,cols in HEADERS.items():
        for row in read(root/(key+".csv"),"omitted method "+cols):
            group = (row["omitted"],row["method"])
            check(group in plans,f"Unknown or unavailable case {group}")
            cases[group][key].append(row)
            counts[key] += 1
    scores = {name:audit_case(name,data,state) for name,data in cases.items()}
    cross_checks(scores,state,tail)
    pair = ("all_films","upper_tail") if tail else ("texture","tile_quartile")
    if tests:
        negative_tests(("none",pair[0]),cases["none",pair[0]],state)
    print("Verified",len(cases),"cases and",dict(counts))
    for method in pair:
        summary = cases["none",method]["summary"][0]
        print(method, {k:summary[k] for k in ("tp","fp","hard","pauc","ceiling","success")})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--tail",action="store_true",help="Audit the separate upper-tail study")
    args = parser.parse_args()
    main(args.folder,args.self_test,args.tail)
