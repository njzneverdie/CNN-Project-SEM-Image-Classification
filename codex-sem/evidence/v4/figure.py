"""Rebuild the public comparison from recorded counts and individual decisions."""
import csv
from functools import lru_cache
from pathlib import Path
import sys
from PIL import Image,ImageDraw,ImageFont

INK="#102d41"
MUTED="#465e6e"
GREEN="#007460"
RUST="#aa3c1d"
PALE="#edf3f5"
BG="#ffffff"


@lru_cache(None)
def font(size,bold):
    for fn in ["/System/Library/Fonts/Supplemental/Arial"+(" Bold" if bold else "")+".ttf",
               "DejaVuSans"+("-Bold" if bold else "")+".ttf"]:
        try:
            return ImageFont.truetype(fn,2*size)
        except OSError:
            pass
    return ImageFont.load_default(size=2*size)


def table(path):
    return list(csv.DictReader(path.read_text().splitlines()))


def render(root,out):
    main=table(root/"results/summary.csv")
    history=table(root/"forward/summary.csv")
    guard=table(root/"guard/summary.csv")
    hard=table(root/"results/hard.csv")
    image=Image.new("RGB",(2600,2050),BG)
    draw=ImageDraw.Draw(image)
    def text(x,y,s,size=17,color=INK,bold=False,anchor="lm"):
        draw.text((2*x,2*y),s,font=font(size,bold),fill=color,anchor=anchor)
    def box(x,y,w,h,color):
        draw.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=color)
    def line(y):
        box(45,y,1210,1,"#d2dee4")
    def cell(x,y,s,color=INK,bold=False):
        text(x,y,s,19,color,bold,"mm")

    text(46,38,"SEM-04     /     NFFA-EUROPE",17,GREEN,True)
    text(1253,38,"Image categories    •    Exploratory evaluation",17,MUTED,False,"rm")
    text(44,95,"The same rule behaved differently on later images",38,INK,True)
    text(46,142,"The distance ratio recovered 9 of 11 persistent misses. Its film error rate rose sharply in the calendar test.",20,MUTED)
    line(177)
    for h,x in enumerate((320,810)):
        text(x,212,["Original date folds","Train before 2015, test from 2015"][h],21,INK,True)
        text(x,247,["121 porous images  /  231 films","71 porous images  /  136 films"][h],17,MUTED)
        for dx,s in [(45,"Hard hits"),(177,"Porous hits"),(352,"Film errors")]:
            text(x+dx,287,s,17,MUTED,True,"mm")
    text(47,287,"Scoring method",17,MUTED,True)
    methods=[("raw5","SEM-03 control"),("relative","Relative distance"),
             ("texture_ridge","Texture ridge"),("ratio","Class-distance ratio"),
             ("agreement","Ratio + LBP agreement")]
    for i,(m,title) in enumerate(methods):
        y=334+i*59
        box(45,y-26,1210,52,"#e0f3ee" if m=="ratio" else PALE if i%2==0 else "#f7f9fa")
        text(58,y,title,18,INK,m=="ratio")
        for h,x in enumerate((320,810)):
            if m=="agreement":
                r,=[v for v in guard if v["setting"]==("paired","calendar")[h] and v["method"]==m]
            elif h:
                r,=[v for v in history if v["setting"]=="calendar" and v["method"]==m]
            else:
                r,=[v for v in main if v["offset"]=="0" and v["method"]==m and
                    v["rule"]==("m05" if m=="raw5" else "p025")]
            np,nf=[(121,231),(71,136)][h]
            fp=int(r["fp"])
            cell(x+45,y,r["hard"]+"/11")
            cell(x+177,y,r["tp"]+"/"+str(np))
            cell(x+352,y,f"{fp}   ({100*fp/nf:.2f}%)",RUST if fp*20>=nf else GREEN,True)
    text(46,623,"Film errors below 5% are green. The calendar check reuses a subset of images and excludes all later references.",17,MUTED)
    line(653)
    text(46,690,"Which of the 11 misses did the distance ratio recover?",24,INK,True)
    text(46,730,"Each row holds out the same July images with a different film fold. Column numbers refer to the image manifest.",17,MUTED)
    ids=sorted({int(r["id"]) for r in hard})
    for j,i in enumerate(ids):
        text(327+j*77,778,str(i),17,MUTED,True,"mm")
    text(1214,778,"Hits",17,MUTED,True,"mm")
    for k in range(4):
        y=818+k*42
        data={int(r["id"]):int(r["p025"]) for r in hard if r["method"]=="ratio" and int(r["offset"])==k}
        text(46,y,["Original pairing","Offset 1","Offset 2","Offset 3"][k],18,INK,not k)
        for j,i in enumerate(ids):
            x=327+j*77
            box(x-34,y-17,68,34,GREEN if data[i] else "#f9e9e3")
            text(x,y,"Hit" if data[i] else "Miss",15,BG if data[i] else RUST,True,"mm")
        cell(1214,y,str(sum(data.values())),INK,True)
    text(46,991,"The ratio uses labeled porous references from other days. No film and porous images share a capture date.",17,MUTED)
    image.resize((1950,1538),Image.Resampling.LANCZOS).save(out)


if __name__=="__main__":
    render(*map(Path,sys.argv[1:]))
