"""Display every date holdout and out-of-fold counts, without pooling raw scores."""
import csv
from functools import lru_cache
from pathlib import Path
import sys
from PIL import Image, ImageDraw, ImageFont

NAMES = [
    ("center", "Brightness, center"), ("brightness", "Brightness, wide"),
    ("ae_mean", "Autoencoder, mean"), ("ae_max", "Autoencoder, max"),
    ("knn", "Global 5-NN"), ("detail", "Global 5-NN, higher res."),
    ("local_mean", "Local 1-NN, mean"), ("local_max", "Local 1-NN, max"),
]
INK, GRAY, TEAL, ORANGE = "#122d3b", "#506675", "#006e61", "#ab4519"
S = 2


@lru_cache(None)
def typeface(size, bold):
    for name in ["/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
                 "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"]:
        try:
            return ImageFont.truetype(name, size*S)
        except OSError:
            pass
    return ImageFont.load_default(size=size*S)


def render(root, output):
    def rows(file):
        return [r for r in csv.DictReader((root/file).read_text().splitlines()) if r["scheme"]=="date"]

    im = Image.new("RGB", (1200*S,815*S), "white")
    draw = ImageDraw.Draw(im)

    def text(x, y, label, size=18, color=INK, bold=False, anchor="lm"):
        draw.text((x*S,y*S),label,fill=color,font=typeface(size,bold),anchor=anchor)

    def line(y):
        draw.line((48*S,y*S,1152*S,y*S),fill="#c8d6da",width=S)

    folds = {(r["method"],int(r["fold"])):r for r in rows("folds.csv")}
    summary = {r["method"]:r for r in rows("summary.csv")}
    days = {int(r["fold"]):r["date"] for r in rows("splits.csv") if r["label"]=="porous"}
    text(48, 41, "SEM-02     /     NFFA-EUROPE", 17, TEAL, True)
    text(1152, 41, "Exploratory analysis     /     352 images", 17, GRAY, anchor="rm")
    text(46, 93, "How well do the scores transfer to a different imaging day?", 36, INK, True)
    text(48, 140, "Each fold holds out one porous date and separate film dates. Each image is tested once per method.", 20, GRAY)
    line(172)
    text(48, 204, "Method", 18, INK, True)
    text(550, 203, "AUROC by held-out porous date", 18, INK, True, "mm")
    text(1002, 203, "Flagged at fixed cutoffs", 18, INK, True, "mm")
    xs = [323,452,581,710]
    for f, x in enumerate(xs):
        text(x, 244, days[f], 16, GRAY, True, "mm")
    for x,label in [(829,"Mean"),(964,"Porous"),(1090,"Films")]:
        text(x, 244, label, 17, GRAY, True, "mm")
    line(266)
    for i,(method,name) in enumerate(NAMES):
        y = 296 + i * 50
        strong = method in ("knn","ae_mean")
        text(48,y,name,19,INK,strong)
        for f,x in enumerate(xs):
            val = float(folds[method,f]["auc"])
            fill = TEAL if val>=0.5 else ORANGE
            bg = "#f1f6f5" if val>=0.5 else "#fff2e9"
            draw.rectangle(((x-57)*S,(y-19)*S,(x+57)*S,(y+19)*S),fill=bg)
            text(x,y,f"{val:.3f}",19,fill,strong,"mm")
        r = summary[method]
        text(829,y,f'{float(r["auc"]):.3f}',20,INK,True,"mm")
        text(964,y,r["tp"]+"/121",19,INK,strong,"mm")
        text(1090,y,r["fp"]+"/231",19,INK,strong,"mm")
        if i in (1,3,5):
            line(y+25)
    line(677)
    text(48,708,"The mean gives each fold equal weight. On 2015-07-01, higher-resolution 5-NN missed all 50 porous images.",17,GRAY)
    text(48,742,"Each cutoff uses calibration films only (rank p ≤ 0.05). Brightness includes contrast. NN = nearest neighbor.",17,GRAY)
    text(48,785,"The two classes share no imaging dates. Morphology and acquisition effects remain confounded.",19,INK,True)
    im.resize((1800, 1223),Image.Resampling.LANCZOS).save(output)


if __name__=="__main__":
    render(*map(Path,sys.argv[1:]))
