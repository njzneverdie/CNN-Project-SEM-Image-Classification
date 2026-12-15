"""Read printed SEM metadata from the 352 dated NFFA images; no SEM-05 scores."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
LOCKS = {
    "results/manifest.csv": "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    "v2/dates.csv": "2506bf1d357b89a3cde44a745b66e76ac41b8b7da7a3f9b064dbef08dbcd25f0",
    "v2/results/splits.csv": "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    "v4/cases.csv": "5da802482ee5d2990a250a071ed003830540019290a838680341457b185a912d",
    "v4/errors.csv": "8a5f005c9563acd3a4100ac2391a07121b58c8842a444eceeee4e47f8a817c23",
    "v4/forward/decisions.csv": "9997a9756667809d44b9e1fc9d0aa1aeba8ad019a1d70bfeb83604190526a34e",
}

# Each key is a zero-based manifest index. All distinct glyphs manually read.
# Scale labels converted to nm, magnification to factors (K X means x1,000).
GLYPHS = {
    "magnification_x": {
        0:50000, 1:100000, 2:629100, 3:50150, 4:1000, 6:40000, 7:200000,
        8:146440, 10:10250, 12:100150, 14:205620, 15:300000, 17:50940,
        18:400610, 23:100940, 24:50560, 28:100000, 29:10000, 30:73670,
        31:105490, 39:20000, 41:208490, 42:20870, 44:99940, 45:15000,
        46:30000, 52:1000, 58:131070, 59:70000, 64:40000, 65:5000,
        68:5210, 74:107120, 78:50000, 85:12720, 95:165900, 97:30000,
        100:280000, 101:189210, 113:250000, 120:267590, 131:46560,
        135:99870, 143:10000, 155:139660, 159:269860, 165:1000,
        176:50870, 181:80000, 203:80000, 204:142130, 207:150000,
        223:10000, 236:20000, 254:202790, 262:392660, 263:121420,
        267:5000, 272:42280, 277:49380, 281:150000, 303:250, 311:243,
        313:2000, 316:1000, 324:300000, 325:10000, 328:5000, 332:25000,
        340:200, 341:500, 355:2500, 359:2500, 367:25000, 383:800000,
        403:5000, 407:50000, 436:100000, 457:25000,
    },
    "scale_nm": {
        0:1000, 1:200, 2:100, 3:1000, 4:20000, 10:2000, 12:200, 18:100,
        29:2000, 52:20000, 64:1000, 65:10000, 68:10000, 155:300,
        165:20000, 203:200, 207:100, 223:2000, 267:10000, 303:100000,
        316:20000, 325:2000, 340:200000, 383:20, 403:10000, 407:1000, 436:200,
    },
    "wd_mm": {
        0:3.0, 2:3.1, 3:3.1, 4:3.0, 8:8.5, 10:3.3, 17:3.4, 18:4.8,
        29:1.9, 34:6.7, 159:1.6, 172:2.0, 304:3.5, 306:3.6,
        318:3.7, 319:2.9, 322:3.7, 336:3.6, 437:3.8,
    },
    "signal": {0:"InLens", 3:"InLens", 4:"InLens", 8:"SE2", 304:"SE2", 316:"SE2", 355:"InLens"},
    "eht_kv": {0:2., 1:5., 3:5., 4:10., 10:10., 18:20., 29:10., 45:20., 304:2., 316:2.},
    "tilt_deg": {3:0., 4:0., 18:45., 48:30., 303:45., 304:70.},
    "stage_t_deg": {0:0., 3:0., 4:0., 316:0.},
}
# Coordinates relative to the top of the white footer, x0, y0, x1, y1.
LARGE = dict(magnification_x=(360,40,534,69), scale_nm=(5,2,140,25),
             signal=(360,5,534,36), eht_kv=(184,6,350,36), wd_mm=(184,39,350,70))
BOXES = {
    "large_stage": dict(**LARGE,stage_t_deg=(537,6,734,36)),
    "large_tilt": dict(**LARGE,tilt_deg=(726,39,901,70)),
    "small": dict(magnification_x=(323,29,435,52), scale_nm=(5,1,150,22),
                  signal=(436,29,540,52), eht_kv=(323,3,435,28),
                  wd_mm=(436,3,540,28), tilt_deg=(679,25,798,41),
                  stage_t_deg=(679,4,798,24)),
    "small_zeiss": dict(magnification_x=(383,32,514,53),scale_nm=(5,1,135,22),
                        signal=(643,5,798,35), eht_kv=(515,1,647,21),
                        stage_t_deg=(804,4,938,30)),
}


def require(ok,what):
    if not ok:
        raise ValueError(what)


def load(file):
    data=(BASE/file).read_bytes()
    require(sha256(data).hexdigest()==LOCKS[file],file)
    return list(csv.DictReader(data.decode().splitlines()))


def glyph(footer,box):
    a,b,c,d=box
    mask=footer[b:d,a:c]<170
    return mask.shape,mask.tobytes()


def fields(footers):
    # Known distinct layouts of the manually selected exemplar rows only.
    templates={}
    for key,refs in GLYPHS.items():
        templates[key]={}
        for i,value in refs.items():
            layout=("small_zeiss" if i in {316,325,355,403,407,436,457} else
                    "small" if len(footers[i])<74 else
                    "large_tilt" if key=="tilt_deg" else "large_stage")
            code=glyph(footers[i],BOXES[layout][key])
            require(code not in templates[key],(i,key,"duplicate template"))
            templates[key][code]=(i,value)
    for i,f in footers.items():
        layouts=("large_stage","large_tilt") if len(f)==74 else ("small","small_zeiss")
        hits=[]
        for layout in layouts:
            matches={k:templates[k].get(glyph(f,box)) for k,box in BOXES[layout].items()}
            if all(matches.values()):
                hits.append((layout,matches))
        require(len(hits)==1,(i,"unknown or ambiguous layout"))
        yield i,*hits[0]


def bar_width(f):
    # Identify two vertical end ticks without relying on the label or magnification.
    patch=f[26:67,4:186] if len(f)==74 else f[24:53,4:186]
    cols=np.flatnonzero((patch<195).sum(axis=0)>16)+4
    require(len(cols)==4 and cols[1]==cols[0]+1 and cols[3]==cols[2]+1,cols)
    width=int(cols[2]-cols[0])
    # Repeat with a common vertical band and three different cutoffs.
    for threshold in (170,200,220):
        second=(f[27:49,4:184]<threshold).mean(axis=0)
        ticks=np.flatnonzero(second>.75)
        require(len(ticks)>=2 and int(ticks[-1]-ticks[0])-1==width,
                ("ambiguous tick separation",threshold))
    return width


def build(source):
    manifest=load("results/manifest.csv")
    dates=load("v2/dates.csv")
    dated={r["path"]:r for r in load("v2/results/splits.csv") if r["scheme"]=="date"}
    footers={}
    logos={}
    exif=Counter()
    for i,(m,d) in enumerate(zip(manifest,dates,strict=True)):
        require(m["path"]==d["path"],i)
        if not d["date"]:
            continue
        r=dated[m["path"]]
        require((d["date"],m["label"])==(r["date"],r["label"]),i)
        file=source/m["path"]
        require(sha256(file.read_bytes()).hexdigest()==m["sha256"],file)
        y=int(d["footer_y"])
        require(y in {608,644,676},i)
        with Image.open(file) as im:
            exif.update(im.getexif().keys())
            gray=im.convert("L")
            logo=gray.crop((907 if y==676 else 952,y,1020,y+(72 if y==676 else 57)))
            logos.setdefault((np.asarray(logo)<170).tobytes(),i)
            footers[i]=np.array(gray.crop((0,y,1024,y+(74 if y==676 else 59))))
    print("EXIF tags",dict(exif),"footer logo exemplar rows",sorted(logos.values()))
    require(not exif and sorted(logos.values())==[0,3,4,57,204,303,316],"Review instrument identification")
    require(len(footers)==len(dated)==352,"wrong cohort size")
    rows=[]
    for i,layout,matches in fields(footers):
        m,d=manifest[i],dates[i]
        width=bar_width(footers[i])
        nm=matches["scale_nm"][1]
        r=dict(id=i,path=m["path"],date=d["date"],label=m["label"],
               footer_y=int(d["footer_y"]),layout=layout,
               magnification_x=matches["magnification_x"][1],scale_nm=nm,
               bar_px=width,nm_per_px=round(nm/width,9))
        for k in GLYPHS:
            exemplar,value=matches.get(k,("",""))
            r[k]=value
            r[k+"_exemplar"]=exemplar
        rows.append(r)
    return rows


def verify(rows):
    byid={r["id"]:r for r in rows}
    products=[r["magnification_x"]*r["scale_nm"]/r["bar_px"] for r in rows]
    m=median(products)
    deviations=[abs(a/m-1) for a in products]
    require(max(deviations)<.02,"Inspect magnification and scale transcription")
    print("Product min, median, max and largest proportional deviation",
          min(products),m,max(products),max(deviations))
    for file in ("v4/cases.csv","v4/errors.csv"):
        covered=set()
        for previous in load(file):
            i=int(previous["row"])
            for k in ("magnification_x","wd_mm","signal","eht_kv","tilt_deg","stage_t_deg"):
                if previous.get(k,"")!="":
                    value=previous[k] if k=="signal" else float(previous[k])
                    require(byid[i][k]==value,(file,i,k))
            covered.add(i)
        print("Prior footer agreement",file,len(covered))
    print("Missing", {k:sum(r[k]=="" for r in rows) for k in GLYPHS})
    print("Formats",Counter(r["layout"] for r in rows))
    print("Templates",sum(len(refs) for refs in GLYPHS.values()))
    for col in ("bar_px","scale_nm"):
        print(col,min(r[col] for r in rows),max(r[col] for r in rows))


def describe(rows):
    calls={int(r["id"]):int(r["flag"]) for r in load("v4/forward/decisions.csv")
           if (r["setting"],r["method"],r["rule"])==("calendar","ratio","p025")}
    require(set(calls)=={r["id"] for r in rows if r["date"]>="2015-01-01"},"Unexpected calendar roster")
    output=[]
    for label in ("films","porous"):
        source=[r for r in rows if r["label"]==label and r["date"]<"2015-01-01"]
        later=[r for r in rows if r["label"]==label and r["date"]>="2015-01-01"]
        for group in (source,later):
            values=[r["magnification_x"] for r in group]
            pixel=[r["nm_per_px"] for r in group]
            print(label,"earlier" if group is source else "later",len(group),
                  "mag",min(values),median(values),max(values),
                  "nm/px",min(pixel),median(pixel),max(pixel),
                  "signals",Counter(r["signal"] for r in group),
                  "voltage",Counter(r["eht_kv"] for r in group))
            print("Coverage",{k:sum(r[k]!="" for r in group) for k in GLYPHS})
            print("Layouts",Counter(r["layout"] for r in group))
        for date in sorted({r["date"] for r in source+later}):
            group=[r for r in source+later if r["date"]==date]
            mags=[r["magnification_x"] for r in group]
            px=[r["nm_per_px"] for r in group]
            output.append(dict(date=date,label=label,n=len(group),mag_min=min(mags),
                               mag_median=median(mags),mag_max=max(mags),
                               nm_per_px_min=min(px),nm_per_px_median=median(px),nm_per_px_max=max(px),
                               inlens=sum(r["signal"]=="InLens" for r in group),
                               se2=sum(r["signal"]=="SE2" for r in group),
                               eht_kv="|".join(str(x) for x in sorted({r["eht_kv"] for r in group})),
                               v4_calendar_flags=sum(calls[r["id"]] for r in group) if group[0]["id"] in calls else ""))
        for k in ("magnification_x","nm_per_px","eht_kv","wd_mm"):
            observed=[r[k] for r in source if r[k]!=""]
            missing=[r for r in later if r[k]==""]
            for desc,fn in [("below",lambda a:a<min(observed)),
                            ("inside",lambda a:min(observed)<=a<=max(observed)),
                            ("above",lambda a:a>max(observed))]:
                g=[r for r in later if r[k]!="" and fn(r[k])]
                print(label,k,desc,len(g),"flags",sum(calls[r["id"]] for r in g))
            if missing:
                print(k,"unavailable",len(missing))
        for keys in [("signal",),("signal","eht_kv"),("magnification_x",),
                     ("signal","eht_kv","magnification_x")]:
            old={tuple(r[k] for k in keys) for r in source}
            extra=[r for r in later if tuple(r[k] for k in keys) not in old]
            print(label,keys,"new",len(extra),"flags",sum(calls[r["id"]] for r in extra))
        for settings in ((),("signal","eht_kv")):
            supported=[r for r in later if any(
                all(r[k]==b[k] for k in settings) and
                b["scale_nm"]*r["bar_px"] <= 2*r["scale_nm"]*b["bar_px"] and
                r["scale_nm"]*b["bar_px"] <= 2*b["scale_nm"]*r["bar_px"] for b in source)]
            print(label,"within factor 2 of prior pixel width",settings,len(supported),
                  "flags",sum(calls[r["id"]] for r in supported))
        for flag in (0,1):
            mags=[r["magnification_x"] for r in later if calls[r["id"]]==flag]
            print(label,"v4 calendar flag",flag,len(mags),"median X",median(mags))
    return output


def write(file,rows):
    with file.open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(source,output):
    rows=build(source)
    verify(rows)
    daily=describe(rows)
    output.mkdir(parents=True,exist_ok=False)
    write(output/"magnification.csv",rows)
    write(output/"scale_days.csv",daily)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
