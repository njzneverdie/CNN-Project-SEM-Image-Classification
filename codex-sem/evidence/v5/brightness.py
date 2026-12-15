"""Diagnose local rank flips from the two brightness interventions without changing calls."""
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from contrast import describe

HERE = Path(__file__).resolve().parent


def read(file):
    with file.open() as fp:
        return list(csv.DictReader(fp))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def main(root, study, out):
    require(not out.exists(),"New output file required")
    cases = {int(r["id"]):r for r in read(HERE/"cases.csv")}
    refs = [float(r["score"]) for r in read(HERE/"results/components.csv")
            if (r["setting"],r["method"],r["role"])==("calendar","local","cal")]
    require(len(refs)==95 and len(cases)==207, "Incomplete study")

    def flag(s):
        return int((1+sum(z>=s for z in refs))*40<=96)

    ops = {"minus20":-20, "plus20":20}
    calls = {(int(r["id"]),r["condition"]):r for r in read(study/"decisions.csv")
             if r["method"]=="local" and r["rule"]=="rank"}
    values = {(int(r["id"]),r["condition"]):float(r["score"]) for r in read(study/"components.csv")
              if r["method"]=="local" and r["cal"]=="0"}
    pix = {(int(r["id"]),r["condition"]):r for r in read(HERE/"pixels.csv")}
    manifest = read(HERE.parent/"results/manifest.csv")
    records = []
    rng = np.random.default_rng(42)
    control = rng.integers(0,256,size=(192,384)).astype(float)
    for sign in (-20,20):
        for x in (control, np.full_like(control, 130.)):
            base, changed = describe(x), describe(x+sign)
            np.testing.assert_allclose(base["local"]*base["white"]**2,
                                       changed["local"]*changed["white"]**2,rtol=1e-12,atol=1e-10)

    for i,r in sorted(cases.items()):
        entry = manifest[i]
        path = root/entry["path"]
        require(sha256(path.read_bytes()).hexdigest()==entry["sha256"], "Source image")
        with Image.open(path) as fp:
            raw = np.asarray(fp.convert("L"))[32:544,0:1023].astype(np.int16)

        def calc(offset, op):
            before = raw+offset
            image = Image.fromarray(np.clip(before,0,255).astype(np.uint8))
            x = np.asarray(image.resize((384,192),Image.Resampling.LANCZOS))
            data = describe(x)
            s, w = data["local"], max(1.,data["white"])
            call = calls[i,op]
            require(sha256(x.tobytes()).hexdigest()==call["pixel_digest"]==pix[i,op]["pixel_digest"],
                    "Thumbnail identity")
            require(abs(s-values[i,op])<1e-13 and flag(s)==int(call["flag"]), "Score/decision mismatch")
            return x.astype(float), s, w

        native, s, w = calc(0,"identity")
        a = s*w*w
        require(flag(s)==int(r["local_rank"]), "Main decision")
        for op,offset in ops.items():
            x,t,v = calc(offset,op)
            b = t*v*v
            ideal = a / max(1.,w+offset)**2
            perfect = describe(native+offset)
            require(abs(perfect["local"]-ideal)<1e-12,"Unclipped algebra")
            norm, residual = a/(v*v), b/(w*w)
            before,actual = flag(s),flag(t)
            mechanism = "unchanged"
            if actual!=before:
                mechanism = {(True,False):"normalization", (False,True):"energy", (True,True):"both",
                             (False,False):"joint"}[flag(norm)==actual, flag(residual)==actual]
            clipped = int(np.count_nonzero((raw+offset<0)|(raw+offset>255)))
            require(clipped==int(pix[i,op]["clipped"]), "Clipping count")
            records.append(dict(id=i,condition=op,label=r["label"],date=r["date"],hard=r["hard"],
                                clipped=clipped,departures=int(np.count_nonzero(x!=native+offset)),
                                w=w,v=v,a=a,b=b,s=s,t=t,ideal=ideal,norm=norm,residual=residual,
                                before=before,actual=actual,ideal_flag=flag(ideal),norm_flag=flag(norm),
                                residual_flag=flag(residual),mechanism=mechanism))
    require(len(records)==414, "Missing observations")
    with out.open("x",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=records[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for op in ops:
        rows = [r for r in records if r["condition"]==op]
        print(op,Counter(r["mechanism"] for r in rows))
        for k in ("ideal_flag","norm_flag","residual_flag"):
            print(k,"disagreements with measured",sum(r[k]!=r["actual"] for r in rows))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
