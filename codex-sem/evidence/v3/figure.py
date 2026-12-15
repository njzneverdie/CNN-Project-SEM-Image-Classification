"""Plot all predeclared comparisons from the verified decision summary."""
import csv
from functools import lru_cache
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont

INK, MUTED, BLUE, RUST = "#122c3a", "#466173", "#006d60", "#ad4318"
METHODS = [("raw","Global 5-NN"),("equalized","Histogram equalized"),
           ("percentile","Percentile stretched"),("local_low","Local, lower detail"),
           ("local_high","Local, higher detail")]
RULES = [("single","Single"),("pooled","Pooled"),("balanced","Day-balanced"),("median","Median")]


@lru_cache(None)
def font(size,bold):
    for path in ["/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
                 "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"]:
        try:
            return ImageFont.truetype(path,size*2)
        except OSError:
            pass
    return ImageFont.load_default(size=size*2)


def render(root,output):
    rows = csv.DictReader((root/"summary.csv").read_text().splitlines())
    data = {(r["method"],r["rule"]):r for r in rows}
    image = Image.new("RGB",(2640,1580),"white")
    draw = ImageDraw.Draw(image)

    def text(x,y,s,size=18,fill=INK,bold=False,anchor="lm"):
        draw.text((2*x,2*y),s,font=font(size,bold),fill=fill,anchor=anchor)

    def rule(y):
        draw.line([(94,2*y),(2546,2*y)],fill="#cbd8dc",width=2)

    text(47,40,"SEM-03     /     NFFA-EUROPE",17,BLUE,True)
    text(1273,40,"Four held-out folds     /     352 images",17,MUTED,anchor="rm")
    text(45,95,"Recovering missed porous images across imaging days",38,INK,True)
    x=47
    for s,color,bold in [("Each cell pairs ",MUTED,False),("porous images found ",BLUE,True),
                         ("with ",MUTED,False),("films falsely flagged ",RUST,True),
                         ("at the 0.05 calibration boundary.",MUTED,False)]:
        text(x,151,s,20,color,bold)
        x+=draw.textlength(s,font=font(20,bold))/2
    rule(187)
    for x,label,den in [(510,"July failure fold","50 porous images from 1 July 2015  /  57 films"),
                        (1025,"All four folds","121 porous images  /  231 films")]:
        text(x,225,label,23,INK,True,"mm")
        text(x,260,den,17,MUTED,False,"mm")
    for start in [510,1025]:
        for j,(_,label) in enumerate(RULES):
            text(start+(j-1.5)*121,306,label,16,MUTED,True,"mm")
    text(47,306,"Image representation",17,MUTED,True)
    rule(329)
    for i,(method,label) in enumerate(METHODS):
        y=366+61*i
        text(47,y,label,19,INK,True)
        for start,fields in [(510,("july_tp","paired_fp")),(1025,("tp","fp"))]:
            for j,(k,_) in enumerate(RULES):
                x=start+(j-1.5)*121
                row=data[method,k]
                main=(method,k)==("equalized","balanced")
                old=(method,k)==("raw","single")
                draw.rectangle(((x-56)*2,(y-24)*2,(x+56)*2,(y+24)*2),
                               fill="#eef6f4" if main else "#f4f7f8",
                               outline=BLUE if main else INK if old else None,width=4)
                text(x-10,y,row[fields[0]],22,BLUE,True,"rm")
                text(x,y,"/",19,MUTED,False,"mm")
                text(x+10,y,row[fields[1]],22,RUST,True)
    rule(650)
    text(47,686,"Dark outline = SEM-02 control. Green outline = primary candidate. Smaller film counts are better.",19,INK,True)
    text(47,727,"The 57 comparison films came from other days. The two categories have no capture dates in common.",18,MUTED)
    text(47,759,"Each method uses the same date folds. Calibration uses source films only. The four folds share training data.",18,MUTED)
    image.resize((1980,1185),Image.Resampling.LANCZOS).save(output)


if __name__=="__main__":
    render(*map(Path,sys.argv[1:]))
