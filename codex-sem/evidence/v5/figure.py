"""Render fixed calendar decisions and their per-day denominators."""
from pathlib import Path
from functools import lru_cache
import sys
import csv
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
INK, MUTED, GREEN, RUST = "#112F43", "#466075", "#006A5A", "#A53718"
PALE, FAINT, MINT, CORAL = "#E4EBEF", "#F3F6F8", "#DCFFF1", "#FFE4D8"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def font(size, bold):
    for name in ("/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
                 "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"):
        try:
            return ImageFont.truetype(name, size*2)
        except OSError:
            pass
    return ImageFont.load_default(size=size*2)


def render(root, out):
    def index(path, stream=False):
        return {(r["method"], r["rule"]): r for r in rows(path) if
                (r["policy"] == "both" if stream else r["setting"] == "calendar")}
    base = index(HERE.parent/"v4/forward/summary.csv")
    main = index(root/"results/summary.csv")
    update = index(root/"stream/summary.csv", True)
    arms = [("Texture rank", "texture", "rank"), ("Local darkness · rank", "local", "rank"),
            ("Pyramid · anchor", "pyramid", "anchor"), ("Texture · anchor", "texture", "anchor")]
    daily = [r for r in rows(root/"results/days.csv") if r["setting"]=="calendar"]
    dates = sorted({r["date"] for r in daily})
    assert len(dates)==8
    im = Image.new("RGB", (2480, 2120), "white")
    d = ImageDraw.Draw(im)
    def txt(x,y,s,size=17,color=INK,b=False,anchor="lm"):
        d.text((2*x,2*y),s,font=font(size,b),fill=color,anchor=anchor)
    def box(x,y,w,h,c):
        d.rectangle((2*x,2*y,2*(x+w),2*(y+h)), fill=c)
    txt(46,40,"SEM   /   05      ACQUISITION-DATE TRANSFER",16,GREEN,True)
    txt(46,89,"Can earlier images set a reliable threshold?",38,INK,True)
    txt(46,135,"Reference images from 2013–14. Evaluation on 71 porous images and 136 films from 2015–16.",20,MUTED)
    box(46,168,1148,2,INK)
    txt(46,202,"Fixed reference library",20,INK,True)
    txt(374,202,"Porous hits   ≥ 40 / 71",19,INK,True)
    txt(764,202,"Film errors   ≤ 6 / 136",19,INK,True)
    txt(1190,202,"Prior 11",18,INK,True,"rm")

    def display(y,name,row,bold):
        txt(46,y,name,18,INK,bold)
        for left, width, n, v, cut, ok in [(374,238,71,int(row["tp"]),40,int(row["tp"])>=40),
                                          (764,217,136,int(row["fp"]),6,int(row["fp"])<=6)]:
            box(left,y-8,width,16,PALE)
            if v:
                box(left,y-8,width*v/n,16,GREEN if ok else RUST)
            box(left+width*cut/n-1,y-13,2,26,INK)
            txt(left+width+14,y,f"{v}  ({v/n:.1%})",16,INK,True)
        txt(1190,y,row["hard"]+" / 11",17,INK,True,"rm")
    display(246,"SEM-03 baseline",base["raw5","m05"],False)
    for j,(label,m,r) in enumerate(arms):
        display(291+j*45,label,main[m,r],j in (1,2))
    box(46,456,1148,1,PALE)
    txt(46,487,"After earlier labels arrive",20,INK,True)
    txt(374,487,"Simulation only. Both classes update after each completed day.",17,MUTED)
    for j in (2,3):
        label,m,r=arms[j]
        display(532+45*(j-2),label,update[m,r],False)
    box(46,620,1148,2,INK)
    txt(46,662,"Where the fixed rules make mistakes",25,INK,True)
    txt(46,700,"Each cell counts images flagged that day. Green cells are hits. Orange cells are false alarms.",17,MUTED)
    txt(46,759,"Acquisition day",17,INK,True)
    for k,date in enumerate(dates):
        x=303+112*k
        txt(x+54,741,"Porous" if k<2 else "Film",15,GREEN if k<2 else RUST,True,"mm")
        txt(x+54,766,date,15,INK,True,"mm")
    for j,(label,m,r) in enumerate(arms):
        y=807+j*45
        txt(46,y,label,18,INK,j in (1,2))
        cells={row["date"]:row for row in daily if (row["method"],row["rule"])==(m,r)}
        for k,date in enumerate(dates):
            cell=cells[date]
            assert (cell["label"]=="porous")== (k<2)
            v,n=int(cell["flagged"]),int(cell["n"])
            x=303+112*k
            c=(GREEN if k<2 else RUST)
            box(x,y-20,108,40,(MINT if k<2 else CORAL) if v else FAINT)
            if v:
                box(x,y+17,108*v/n,3,c)
            txt(x+54,y,f"{v} / {n}",17,c if v else MUTED,True,"mm")
    txt(46,997,"Bars show percentages. Black ticks mark the count limits. All 11 prior misses are in the first test day.",16,MUTED)
    txt(46,1026,"No date contains both classes. The same images were studied previously. Only image category labels are available.",16,MUTED)
    with out.open("xb") as fp:
        im.save(fp,"PNG")


if __name__ == "__main__":
    render(*map(Path,sys.argv[1:]))
