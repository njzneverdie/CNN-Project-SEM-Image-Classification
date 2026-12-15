"""Plot the exported ROC curves and exact 128x128 input of the selected miss."""
import csv
from functools import lru_cache
from itertools import groupby
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont
from run import preprocess, sha

INK, GRAY, TEAL, ORANGE, GRID = "#102e3c", "#506675", "#00776c", "#bb4f1a", "#dde5e9"
S = 2


@lru_cache(None)
def font(size, bold):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial" + (" Bold" if bold else "") + ".ttf",
        "DejaVuSans" + ("-Bold" if bold else "") + ".ttf",
    ]
    for f in candidates:
        try:
            return ImageFont.truetype(f, size * S)
        except OSError:
            pass
    return ImageFont.load_default(size * S)


def roc(rows, key):
    pos = sum(r["label"] == "porous" for r in rows)
    tp = fp = 0
    yield 0, 0
    score = lambda r: float(r[key])
    for _, group in groupby(sorted(rows, key=score, reverse=True), score):
        for r in group:
            tp += r["label"] == "porous"
            fp += r["label"] == "films"
        yield fp / (len(rows) - pos), tp / pos


def render(root, results, output):
    def read(name):
        return json.loads((results / name).read_text())

    def table(name):
        return list(csv.DictReader((results / name).read_text().splitlines()))

    rows = table("scores.csv")
    metrics = read("metrics.json")
    thresholds = read("lock.json")["thresholds"]
    miss = read("failure.json")
    im = Image.new("RGB", (1200*S, 810*S), "#ffffff")
    draw = ImageDraw.Draw(im)

    def text(x, y, label, size=18, color=INK, bold=False, anchor="lm"):
        draw.text((x*S, y*S), label, fill=color, font=font(size, bold), anchor=anchor)

    def line(points, color=GRID, width=1):
        draw.line([(x*S, y*S) for x, y in points], fill=color, width=width*S, joint="curve")

    text(54, 41, "NFFA-EUROPE    /    SEM IMAGE COMPARISON", 16, TEAL, True)
    text(1146, 41, "230 held-out images", 17, GRAY, anchor="rm")
    text(52, 94, "Can reconstruction error distinguish porous surfaces from films?", 34, INK, True)
    text(54, 144, "Both methods learned from 181 films. Cutoffs were fixed on 61 validation films before testing.", 21, GRAY)
    line([(54, 180), (1146, 180)])
    text(54, 216, "Porous images flagged (%)", 19, INK, True)
    left, top, side = 106, 258, 404
    for i in range(5):
        x, y = left + side*i/4, top + side*(1-i/4)
        line([(left, y), (left+side, y)])
        line([(x, top), (x, top+side)])
        text(left-12, y, str(i*25), 16, GRAY, anchor="rm")
        text(x, top+side+23, str(i*25), 16, GRAY, anchor="mm")
    for i in range(0, side, 14):
        line([(left+i, top+side-i), (left+i+6, top+side-i-6)], "#9aabb4", 2)
    text(308, 718, "Films falsely flagged (%)", 18, INK, True, "mm")
    for x, label in [(581,"Method"), (885,"AUROC"), (997,"Porous"), (1112,"Films")]:
        text(x, 216, label, 17, GRAY, True, "lm" if x == 581 else "mm")
    for method, label, color, y in [("baseline", "Brightness + contrast", ORANGE, 268),
                                      ("ae", "Autoencoder", TEAL, 318)]:
        m = metrics[method]
        line([(left+side*x, top+side*(1-yv)) for x, yv in roc(rows, method)], color, 3)
        x0, y0 = left+side*m["fpr"], top+side*(1-m["recall"])
        draw.ellipse(((x0-7)*S,(y0-7)*S,(x0+7)*S,(y0+7)*S), fill=color, outline="white", width=2*S)
        text(581, y, label, 20, color, True)
        for x, value in [(885, f'{m["auc"]:.3f}'), (997, f'{m["tp"]}/169'), (1112, f'{m["fp"]}/61')]:
            text(x, y, value, 20, INK, True, "mm")
    text(581, 364, "Dots and counts show images flagged at the fixed cutoffs.", 17, GRAY)
    delta = metrics["ae_minus_baseline"]
    low, high = delta["ci95"]
    text(581, 389, f'AE minus baseline AUROC {delta["auc"]:+.3f}   (95% CI  {low:+.3f} to {high:+.3f})', 17, INK, True)
    line([(581, 410), (1146, 410)])
    if miss and miss["label"] == "porous":
        path = root / miss["path"]
        expected = next(r["sha256"] for r in table("manifest.csv") if r["path"] == miss["path"])
        if sha(path.read_bytes()) != expected:
            raise ValueError("Failure image does not match manifest")
        with Image.open(path) as raw:
            tensor = preprocess(raw.convert("L"))
        tile = Image.fromarray(tensor).resize((200*S, 200*S), Image.Resampling.NEAREST)
        im.paste(tile, (581*S, 460*S))
        text(581, 431, "Lowest-scoring porous image missed by the autoencoder", 19, INK, True)
        text(808, 477, "Reconstruction error", 17, TEAL, True)
        text(808, 510, f'{miss["ae"]:.6f}   /   cutoff {thresholds["ae"]:.6f}', 19)
        text(808, 556, "Brightness + contrast", 17, ORANGE, True)
        text(808, 589, f'{miss["baseline"]:.3f}   /   cutoff {thresholds["baseline"]:.3f}', 19)
        text(808, 640, "Both scores fall below their cutoffs.", 18, INK, True)
        text(581, 689, "Model input, enlarged from 128 x 128 pixels", 16, GRAY)
    line([(54, 745), (1146, 745)])
    text(54, 765, "Image categories only. No defect labels, specimen IDs or batch IDs.", 16, INK, True)
    text(54, 791, "R. Aversa, M. H. Modarres, S. Cozzini & R. Ciancio (2018), NFFA-EUROPE SEM v1.0. CC BY 4.0. Grayscale center crop, resized.", 15, GRAY)
    im.resize((1800, 1215), Image.Resampling.LANCZOS).save(output)


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))
