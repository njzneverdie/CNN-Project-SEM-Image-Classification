"""Render every fixed operating point, preserving the primary row and error budget."""
from pathlib import Path
from functools import lru_cache
import csv
import sys
from PIL import Image,ImageDraw,ImageFont

DARK,SLATE,PALE,GRID = "#14344A","#466071","#F0F5F7","#DCE6EB"
GREEN,RED,BLUE = "#00705A","#AA391A","#176397"
LABELS = {"texture":"Native texture · baseline","pyramid":"Pyramid · SEM-05",
          "tile_quartile":"Fourth-highest tile · primary", "tile_mean":"Mean tile",
          "tile_max":"Maximum tile","early":"Early layer","middle":"Middle layer",
          "late":"Late layer","centered":"Centered texture","day_axis":"Day-balanced axis",
          "all_films":"All training films","upper_tail":"Top 5% of training films"}


@lru_cache(None)
def font(size,bold):
    for name in ("/System/Library/Fonts/Supplemental/Arial"+(" Bold" if bold else "")+".ttf",
                 "DejaVuSans"+("-Bold" if bold else "")+".ttf"):
        try:
            return ImageFont.truetype(name,2*size)
        except OSError:
            pass
    return ImageFont.load_default(size=2*size)


def render(root,output):
    rows = {}
    for name in ("results","tail"):
        with (root/name/"summary.csv").open() as fp:
            rows.update({r["method"]:r for r in csv.DictReader(fp) if r["omitted"]=="none"})
    if rows.keys()!=LABELS.keys():
        raise ValueError("Expected all operating points")
    im = Image.new("RGB",(2480,2190),"white")
    draw = ImageDraw.Draw(im)
    def box(x,y,w,h,c):
        draw.rectangle((x*2,y*2,(x+w)*2,(y+h)*2),fill=c)
    def text(x,y,msg,size=17,c=DARK,b=False,anchor="lm"):
        draw.text((x*2,y*2),msg,font=font(size,b),fill=c,anchor=anchor)
    text(44,40,"SEM   /   06      LOW FALSE-ALARM EVALUATION",16,GREEN,True)
    text(44,93,"Can we flag 40 porous images with at most 6 film errors?",36,DARK,True)
    text(44,141,"2013–14 references. The same 207 later images in every row. Both count limits must hold together.",20,SLATE)
    box(44,173,1152,2,DARK)
    for x,msg in [(44,"Scoring method"),(366,"Hits / 71"),(704,"Film errors / 136"),(1030,"Prior 11"),(1156,"Both")]:
        text(x,205,msg,18,DARK,True)
    text(366,234,"At least 40",16,GREEN,True)
    text(704,234,"At most 6",16,GREEN,True)
    text(1030,234,"Hits",16,SLATE)
    text(1156,234,"Met?",16,SLATE)
    for j,(name,label) in enumerate(LABELS.items()):
        if j==10:
            box(44,803,1152,1,GRID)
            text(44,836,"Supplementary training comparison",19,BLUE,True)
        y = 281+53*j+(61 if j>=10 else 0)
        if name=="tile_quartile":
            box(34,y-24,1172,48,"#E8F4FD")
        elif j%2==1:
            box(34,y-24,1172,48,PALE)
        row = rows[name]
        text(44,y,label,18,BLUE if name=="tile_quartile" else DARK,name in ("tile_quartile","texture"))
        tp,fp = int(row["tp"]),int(row["fp"])
        for start,w,n,count,limit,passed in [(366,225,71,tp,40,tp>=40),(704,200,136,fp,6,fp<=6)]:
            box(start,y-8,w,16,GRID)
            if count:
                box(start,y-8,w*count/n,16,GREEN if passed else RED)
            box(start+w*limit/n-1,y-13,2,26,DARK)
            text(start+w+14,y,f"{count}  ({count/n:.1%})",16,DARK,True)
        text(1053,y,str(row["hard"]),18,DARK,True,"mm")
        ok = tp>=40 and fp<=6
        if ok!=bool(int(row["success"])):
            raise ValueError(name)
        text(1178,y,"Yes" if ok else "No",17,GREEN if ok else RED,True,"mm")
    box(44,970,1152,1,GRID)
    text(44,1006,"Black ticks mark the count limits. Green bars meet the individual limit. Decisions use source-only calibration.",17,SLATE)
    text(44,1041,"The prior 11 are a subset of the 71 porous images. Labels describe image categories. No day contains both classes.",17,SLATE)
    with output.open("xb") as fp:
        im.save(fp,"PNG")


if __name__=="__main__":
    render(*map(Path,sys.argv[1:]))
