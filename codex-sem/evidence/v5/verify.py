"""Offline SEM-05 arithmetic and role audit, independent of the study implementation."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
import math
from struct import pack
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
LOCKS = {
    "v5/contrast.csv": "c42416d61920d782a4b2e10033fa2c877328f8149cb9c388791446309c55cc90",
    "v5/PROTOCOL.md": "240493c260f35c933784ac36b6296d38cf552ee6cb725b078dcfdd0cad6945a3",
    "results/manifest.csv": "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    "v2/results/splits.csv": "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    "v2/results/links.csv": "ba70f2831eaa941703190c438fd62fb749e5e42559a143a5077b02da1c2592b1",
    "v3/results/july.csv": "755bf0a8383d0cf59fbebaaaefce62da55d6c8d4df4ecfeee50a9d7b83e6930c",
    "v4/forward/roles.csv": "2408c00a80c9639a249f63bfec66a8e0bf0768d756dd829dec4be852c220c890",
    "v4/forward/scores.csv": "bf92ff8c525fed87107253880d74588f5389e1de41611164a3a46fba5cd52834",
    "v4/forward/decisions.csv": "9997a9756667809d44b9e1fc9d0aa1aeba8ad019a1d70bfeb83604190526a34e",
    "v4/results/scores.csv": "566d71794a8719e543168891a1a5aea677fd6256fcd8885798c8959c2dcde493",
    "v4/results/banks.csv": "41ef12f2fe66544f9453468ee11dc10dbc911fa4588db2ddf303365ba4f73cef",
    "v4/results/decisions.csv": "d9bff92166625c5d3b17a76b8645a21b959f7343c31e8235ac8229a64787e35c",
}
METHODS = ("texture","pyramid","dark","thick","local")
RULES = ("rank","margin","anchor")
HEADERS = {
    "roles": "setting fold cal id role date",
    "calibration": "setting fold cal method n q25 q75 iqr q95 maximum source_center anchor_cut",
    "folds": "setting method rule fold tp fp positives negatives auc",
    "components": "setting fold cal method role id score",
    "decisions": "setting fold method id rank margin anchor rank_flag margin_flag anchor_flag",
    "summary": "setting method rule hard july tp fp tn fn gained lost worst_fpr day_fpr auc ceiling all_days success",
    "days": "setting method rule date label n flagged",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path, key=None):
    with path.open(newline="",encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream,strict=True)
        if key:
            require(sorted(reader.fieldnames or []) == sorted(HEADERS[key].split()), f"{key} headers")
        for row in reader:
            require(None not in row and None not in row.values(),f"Malformed row {path.name}:{reader.line_num}")
            yield row


def close(actual,expected,where):
    require(math.isfinite(expected) and abs(float(actual)-expected) <= 1e-10,
            f"{where}: got {actual}, expected {expected}")


def index_unique(rows, fields):
    data = {}
    for row in rows:
        key = tuple(row[f] for f in fields.split())
        require(key not in data,f"Duplicate key {key}")
        data[key] = row
    return data


class History:
    """Rebuild earlier role plans and the frozen ratio control."""
    def __init__(self):
        for name,expected in LOCKS.items():
            require(sha256((BASE/name).read_bytes()).hexdigest()==expected,f"Changed input {name}")
        ids = {r["path"]:i for i,r in enumerate(load(BASE/"results/manifest.csv"))}
        self.meta = {ids[r["path"]]:r for r in load(BASE/"v2/results/splits.csv") if r["scheme"]=="date"}
        self.links = [(int(r["i"]),int(r["j"])) for r in load(BASE/"v2/results/links.csv")]
        self.july = {i for i,r in self.meta.items() if r["date"]=="2015-07-01"}
        self.hard = self.july-{ids[r["path"]] for r in load(BASE/"v3/results/july.csv") if int(r["flag"])}
        require(len(self.july)==50 and len(self.hard)==11,"Unrecognized challenge roster")
        self.scalar = {int(r["id"]):r for r in load(HERE/"contrast.csv")}
        require(set(self.scalar)==set(self.meta),"Scalar inventory")
        self.rosters = {}
        self.old = {}
        self.ratios = {}
        self.test = {}
        self._calendar()
        self._paired()
        self._check()

    def _calendar(self):
        def earlier(name):
            return [r for r in load(BASE/"v4/forward"/(name+".csv")) if r["setting"]=="calendar"]
        for c in range(3):
            role = {}
            for r in earlier("roles"):
                if int(r["cal"]) == c:
                    i = int(r["id"])
                    require(i not in role and r["fold"]=="0","Calendar ID")
                    require((r["label"],r["date"]) == (self.meta[i]["label"],self.meta[i]["date"]),"Date/label")
                    role[i] = r["role"]
            require({i for i,v in role.items() if v=="test"} ==
                    {i for i,r in self.meta.items() if r["date"]>="2015-01-01"}, "Calendar boundary")
            self.rosters["calendar",0,c] = role
        for r in earlier("scores"):
            self.ratios["calendar",0,int(r["cal"]),r["role"],int(r["id"])] = float(r["ratio"])
        for r in earlier("decisions"):
            if r["method"]=="ratio":
                self.old["calendar",0,int(r["id"])] = Fraction(r["rank"]),int(r["flag"])

    def _paired(self):
        def historical(name):
            return [r for r in load(BASE/"v4/results"/(name+".csv")) if r["offset"]=="0"]
        banks = defaultdict(dict)
        for r in historical("banks"):
            banks[int(r["film"]),int(r["cal"])][int(r["id"])] = r["label"]
        for f in range(4):
            for c in range(4):
                if c==f:
                    continue
                role = {}
                for i,r in self.meta.items():
                    fold = int(r["fold"])
                    if fold==f:
                        role[i] = "test"
                    elif r["label"]=="films" and fold==c:
                        role[i] = "cal"
                    else:
                        role[i] = r["label"]
                require({i:v for i,v in role.items() if v in ("films","porous")}==banks[f,c],
                        "Paired bank membership")
                self.rosters["paired",f,c] = role
        for r in historical("scores"):
            self.ratios["paired",int(r["film"]),int(r["cal"]),r["role"],int(r["id"])] = float(r["ratio"])
        for r in historical("decisions"):
            if r["method"]=="ratio":
                self.old["paired",int(r["film"]),int(r["id"])] = Fraction(r["pooled"]),int(r["p025"])

    def _check(self):
        for (s,f,c),role in self.rosters.items():
            require(set(role)==set(self.meta),"Role inventory")
            test = {i for i,v in role.items() if v=="test"}
            require(self.test.setdefault((s,f),test)==test,"Rotations changed a test roster")
            for i,v in role.items():
                require(v=="test" or (v in ("cal","films") and self.meta[i]["label"]=="films")
                        or (v=="porous" and self.meta[i]["label"]=="porous"),"Invalid training class")
                if v in ("cal","test"):
                    require((s,f,c,v,i) in self.ratios,"Missing earlier score")
            for k in ("date","group"):
                seen = {}
                for i,v in role.items():
                    require(seen.setdefault(self.meta[i][k],v)==v,"Cross-role "+k)
            for a,b in self.links:
                if a in role and b in role:
                    require(role[a]==role[b],"Linked field leaked")
            positives = {i for i,v in role.items() if v=="porous"}
            days = {self.meta[i]["date"] for i in positives}
            require(len(days)==(2 if s=="calendar" else 3),"Unexpected positive dates")
            for day in days:
                bank = {j for j in positives if self.meta[j]["date"]!=day}
                require(len(bank)>=5 and not bank&test,"Insufficient disjoint positive bank")
        require(len(self.rosters)==15 and len(self.test)==5 and len(self.old)==559,"Unexpected historical plans")
        require(set(self.old)=={(s,f,i) for (s,f),g in self.test.items() for i in g},"Control targets")


def quantile(values,pct):
    seq = sorted(values)
    k,r = divmod((len(seq)-1)*pct,100)
    if r==0:
        return seq[k]
    # Linear interpolation without NumPy, including fractional indices.
    return ((100-r)*seq[k]+r*seq[k+1])/100


def rotation_limits(cal,pos_by_day):
    q95 = quantile(cal,95)
    positive = math.fsum(median(v) for v in pos_by_day.values()) / len(pos_by_day)
    q25,q75 = quantile(cal,25),quantile(cal,75)
    return dict(n=len(cal),q25=q25,q75=q75,iqr=max(1e-12,q75-q25),q95=q95,maximum=max(cal),
                source_center=positive,anchor_cut=(q95+max(q95,positive))/2)


def classify(rank,margin,anchor):
    return dict(rank=rank,margin=margin,anchor=anchor,rank_flag=int(rank<=Fraction(1,40)),
                margin_flag=int(margin>0),anchor_flag=int(anchor>0))


def reconstruct(hist,methods,records):
    component = index_unique(records,"setting fold cal method role id")
    scalars,limits = {},{}
    batches = defaultdict(list)
    for (s,f,c),role in hist.rosters.items():
        for m in methods:
            values = {"cal":{},"test":{},"positive":{}}
            for i,v in role.items():
                if v=="films":
                    continue
                v = "positive" if v=="porous" else v
                key = s,str(f),str(c),m,v,str(i)
                require(key in component,f"Missing query {key}")
                z = float(component.pop(key)["score"])
                require(math.isfinite(z),f"Nonfinite score {key}")
                if m=="texture" and v!="positive":
                    close(z,math.log(hist.ratios[s,f,c,v,i]),key)
                if m in ("dark","thick","local"):
                    require(z==float(hist.scalar[i][m]),f"Scalar differs from locked input {key}")
                    require(scalars.setdefault((m,i),z)==z,f"Scalar depends on bank {key}")
                    require(z>=0 and (m=="local" or z<=1),f"Scalar outside expected range {key}")
                values[v][i] = z
            by_day = defaultdict(list)
            for i,z in values["positive"].items():
                by_day[hist.meta[i]["date"]].append(z)
            cal = list(values["cal"].values())
            lim = rotation_limits(cal,by_day)
            limits[s,str(f),str(c),m] = lim
            batches[s,f,m].append((cal,values["test"],lim["maximum"],lim["anchor_cut"],lim["iqr"]))
    require(not component,"Unexpected query or method")
    expected = {}
    for (s,f,m),parts in batches.items():
        require(len(parts)==3,"Expected three rotations")
        for i in hist.test[s,f]:
            b = sum(sum(a>=test[i] for a in cal) for cal,test,*_ in parts)
            rank = Fraction(1+b,1+sum(len(v[0]) for v in parts))
            margin = median((test[i]-q)/span for _,test,q,_,span in parts)
            anchor = median((test[i]-h)/span for _,test,_,h,span in parts)
            item = classify(rank,margin,anchor)
            if m=="texture":
                require((rank,item["rank_flag"])==hist.old[s,f,i],"Texture control differs from SEM-04")
            expected[s,str(f),m,str(i)] = item
    return expected,limits


def score_pairs(positive,negative):
    # Larger scores rank earlier. All score ties are indivisible.
    wins = sum(x>y for x in positive for y in negative)
    ties = sum(x==y for x in positive for y in negative)
    auc = (wins+0.5*ties)/(len(positive)*len(negative))
    ceiling = sum(sum(y>=x for y in negative) <= 6 for x in positive)
    return auc,ceiling


def success(setting,tp,fp,hard,july):
    if setting=="calendar":
        return int(tp>=40 and fp<=6)
    return int(tp>=80 and fp<=11 and hard>=1 and july>=22)


def derived(hist,methods,decisions):
    days,summary,by_fold = {},{},{}
    for setting,folds in (("calendar",[0]),("paired",range(4))):
        test = set.union(*(hist.test[setting,f] for f in folds))
        pos = {i for i in test if hist.meta[i]["label"]=="porous"}
        neg = test-pos
        baseline = {i for f in folds for i in hist.test[setting,f] if hist.old[setting,f,i][1]}
        for m in methods:
            for rule in RULES:
                key = setting,m,rule
                auc,flagged = [],set()
                for f in folds:
                    scores = {}
                    for i in hist.test[setting,f]:
                        item = decisions[setting,str(f),m,str(i)]
                        scores[i] = -item[rule] if rule=="rank" else item[rule]
                        if item[rule+"_flag"]:
                            flagged.add(i)
                    a,ceiling = score_pairs([v for i,v in scores.items() if i in pos],
                                            [v for i,v in scores.items() if i in neg])
                    auc.append(a)
                    g = hist.test[setting,f]
                    by_fold[key+(str(f),)] = dict(tp=len(pos&g&flagged),fp=len(neg&g&flagged),
                            positives=len(pos&g),negatives=len(neg&g),auc=a)
                rates = []
                for d in {hist.meta[i]["date"] for i in test}:
                    g = {i for i in test if hist.meta[i]["date"]==d}
                    label, = {hist.meta[i]["label"] for i in g}
                    n,k = len(g),len(g&flagged)
                    days[key+(d,)] = dict(label=label,n=n,flagged=k)
                    if label=="films":
                        rates.append(Fraction(k,n))
                tp,fp = len(flagged&pos),len(flagged&neg)
                hard,july = len(flagged&hist.hard),len(flagged&hist.july)
                summary[key] = dict(hard=hard,july=july,tp=tp,fp=fp,tn=len(neg)-fp,fn=len(pos)-tp,
                    gained=len((flagged-baseline)&pos),lost=len((baseline-flagged)&pos),
                    worst_fpr=float(max(rates)),day_fpr=float(sum(rates)/len(rates)),
                    auc=math.fsum(auc)/len(auc),ceiling=ceiling if setting=="calendar" else "",
                    all_days=int(max(rates)<Fraction(1,20)),success=success(setting,tp,fp,hard,july))
    return days,summary,by_fold


def compare(actual,fields,expected):
    observed = index_unique(actual,fields)
    require(observed.keys()==expected.keys(),"Missing or unexpected rows in "+fields)
    for key,item in expected.items():
        for field,wanted in item.items():
            val = observed[key][field]
            if isinstance(wanted,float):
                close(val,wanted,(key,field))
            elif isinstance(wanted,Fraction):
                require(Fraction(val)==wanted,f"{key}: {field}")
            else:
                require(str(wanted)==val,f"{key}: {field}")


def provenance(root,methods,hist):
    obj = json.loads((root/"design.json").read_text())
    names = ["../v4/forward/decisions.csv","../v4/forward/roles.csv","../v4/results/design.json",
             "PROTOCOL.md","contrast.py","evaluate.py","zoom.py"]
    require(obj["inputs"]=={s:sha256((HERE/s).read_bytes()).hexdigest() for s in names},"Changed inputs")
    require(obj["outputs"]=={k+".csv":sha256((root/(k+".csv")).read_bytes()).hexdigest()
                             for k in HEADERS},"Changed exports")
    require(obj["partial"] is ("pyramid" not in methods),"Wrong partial flag")
    features = obj["features"]
    require(set(features)==set(methods),"Feature roster")
    for h in features.values():
        require(len(h)==64 and len(bytes.fromhex(h))==32,"Invalid feature digest")
    for m in ("dark","thick","local"):
        raw = b"".join(pack("<d",float(hist.scalar[i][m])) for i in sorted(hist.scalar))
        require(sha256(raw).hexdigest()==features[m],"Changed scalar array "+m)
    require(features["texture"]=="e29a1b0f854b15d4fcaa249d2cc7d45033390832e22e23d0a0ed42acb3b20b97",
            "Changed SEM-04 texture subset")


KEYS = {"roles":"setting fold cal id","calibration":"setting fold cal method",
        "decisions":"setting fold method id","folds":"setting method rule fold",
        "days":"setting method rule date","summary":"setting method rule"}


def expected_outputs(hist,methods,records):
    roles = {(s,str(f),str(c),str(i)):dict(role=v,date=hist.meta[i]["date"])
             for (s,f,c),role in hist.rosters.items() for i,v in role.items()}
    predictions,limits = reconstruct(hist,methods,records)
    days,totals,folds = derived(hist,methods,predictions)
    return dict(roles=roles,decisions=predictions,calibration=limits,days=days,summary=totals,folds=folds)


def self_test(hist,methods,tables,expected):
    boundary = classify(Fraction(1,40),0,0)
    require(boundary["rank_flag"] and not boundary["margin_flag"] and not boundary["anchor_flag"],
            "Rank includes the boundary while margins exclude zero")
    require(not classify(Fraction(1,39),1,1)["rank_flag"], "Rank just outside")
    require(quantile([0.,2.,6.,8.],25)==1.5,"Quantile interpolation")
    lim = rotation_limits([0.,0.,0.],{"a":[2.],"b":[6.,6.,6.]})
    require(lim["iqr"]==1e-12 and lim["source_center"]==4 and lim["anchor_cut"]==2,
            "Equal-weight positive days or IQR floor")
    require(rotation_limits([5.,5.],{"a":[0.]})["anchor_cut"]==5,"Lower anchor")
    require(score_pairs([3,2,1],[2]*7)==(0.5,1),"Tied seventh film")
    require(score_pairs([3,2,1],[2]*6+[0])==(12/21,3),"Exact six-error budget")
    for s,tp,fp,h,j in [("calendar",40,6,0,0),("paired",80,11,1,22)]:
        require(success(s,tp,fp,h,j) and not success(s,tp-1,fp,h,j)
                and not success(s,tp,fp+1,h,j),"Success boundary")
    require(not success("paired",100,3,0,22) and not success("paired",100,3,1,21),"Pairing limits")
    count = 0
    for k,rows in tables.items():
        # Re-run logic on corrupted rows in memory, bypassing the earlier file digest checks.
        def altered():
            yield rows[:-1]
            yield rows+[rows[-1]]
            if k=="components":
                for role,method,val in [("positive","texture","nan"),("test","texture","999"),
                                        ("cal","dark","999")]:
                    j = next(i for i,r in enumerate(rows) if r["method"]==method and r["role"]==role)
                    yield rows[:j]+[dict(rows[j],score=val)]+rows[j+1:]
            for field in HEADERS[k].split():
                if k=="components" and field=="score":
                    continue
                yield [{**rows[0],field:"-12345"}]+rows[1:]
        for corrupt in altered():
            try:
                if k=="components":
                    reconstruct(hist,methods,corrupt)
                else:
                    compare(corrupt,KEYS[k],expected[k])
            except (ValueError,KeyError):
                count += 1
            else:
                raise AssertionError("Undetected corruption in "+k)
    print("Passed synthetic rank, tie, IQR and boundary tests. Rejected",count,"damaged tables.")


def main(root,partial=False,test=False):
    hist = History()
    methods = [m for m in METHODS if not partial or m!="pyramid"]
    provenance(root,methods,hist)
    tables = {k:list(load(root/(k+".csv"),k)) for k in HEADERS}
    expected = expected_outputs(hist,methods,tables["components"])
    for k,items in expected.items():
        compare(tables[k],KEYS[k],items)
    if test:
        self_test(hist,methods,tables,expected)
    print("Partial" if partial else "Full", "SEM-05 verified:",
          ", ".join(f"{len(v)} {k}" for k,v in tables.items()))
    for m,rule in (("texture","rank"),("local","rank"),("pyramid","anchor")):
        if m in methods:
            row = expected["summary"]["calendar",m,rule]
            print("calendar",m,rule,"TP",row["tp"],"FP",row["fp"],
                  "ceiling",row["ceiling"],"success",row["success"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--partial",action="store_true",help="Audit the initial run without pyramid features")
    parser.add_argument("--self-test",action="store_true",help="Exercise intentional in-memory corruption")
    args = parser.parse_args()
    main(args.root,args.partial,args.self_test)
