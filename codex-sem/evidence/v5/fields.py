"""Scale-constrained translation audit. Read-only inputs, no change to decisions."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import sys

for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
LOCKS = {
    "FIELD_PLAN.md": "920993ca6adf4a8cd7db2f88561af6da0adebe29e652cf9e20d6a5fa23a78876",
    "../results/manifest.csv": "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    "../v2/results/links.csv": "ba70f2831eaa941703190c438fd62fb749e5e42559a143a5077b02da1c2592b1",
    "../v2/results/splits.csv": "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    "../v3/results/july.csv": "755bf0a8383d0cf59fbebaaaefce62da55d6c8d4df4ecfeee50a9d7b83e6930c",
    "magnification.csv": "3f2d256babd168346456502dcfa3ca2f68619ce79c917412134179bc2448e05b",
    "results/decisions.csv": "80845e6899d4fd02f3fce7ff374fdfa7db997fe0e7cdc5a42508615fa3b422ee",
}
FP = (7, 169, 254, 281)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(file):
    with (HERE / file).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def inputs():
    for f, h in LOCKS.items():
        check(digest(HERE / f) == h, f)
    manifest = read("../results/manifest.csv")
    ids = {r["path"]: i for i, r in enumerate(manifest)}
    dated = {ids[r["path"]]: r for r in read("../v2/results/splits.csv") if r["scheme"] == "date"}
    scale = {}
    for r in read("magnification.csv"):
        i = int(r["id"])
        check(all(r[k] == dated[i][k] for k in ("label", "path", "date")), ("roster", i))
        scale[i] = Fraction(int(r["scale_nm"]), int(r["bar_px"]))
        check(scale[i] > 0 and abs(float(scale[i])-float(r["nm_per_px"])) <= 5.1e-10, ("nm/px", i))
    check(len(scale) == 352 and scale.keys() == dated.keys(), "dated images")
    return manifest, dated, scale


def geometry(i, j, spacing):
    # The full 1,023 x 512 crop maps to 256 x 128. Only the ratio matters.
    c, f = sorted((i, j), key=lambda k: (-spacing[k], k))
    ratio = spacing[c] / spacing[f]
    if ratio > 4:
        return None
    w, h = round(128 / ratio), round(64 / ratio)
    return c, f, ratio, w, h


def resize(crop, size):
    return np.asarray(crop.resize(size, Image.Resampling.LANCZOS))


def prepare(root, manifest, spacing, requested):
    # Read each JPEG once and keep only resampled uint8 views.
    images = {}
    for i in sorted(spacing):
        path = root / manifest[i]["path"]
        check(digest(path) == manifest[i]["sha256"], path)
        with Image.open(path) as im:
            check(im.width >= 1023 and im.height >= 544, path)
            crop = im.convert("L").crop((0, 32, 1023, 544))
        images[i] = {size: resize(crop, size) for size in sorted(requested[i] | {(256, 128)})}
    return images


def direct(a, b):
    x, y = a.astype(float), b.astype(float)
    x -= x.mean()
    y -= y.mean()
    denom = math.sqrt(float((x*x).sum()) * float((y*y).sum()))
    return float((x*y).sum()) / denom if denom else None


def integral(a):
    return np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def windows(table, w, h):
    return table[h:, w:] + table[:-h, :-w] - table[h:, :-w] - table[:-h, w:]


class Field:
    def __init__(self, pixels):
        self.pixels = pixels
        a = pixels.astype(np.int64)
        self.spectrum = np.fft.rfft2(a)
        self.sums = integral(a)
        self.squares = integral(a*a)

    def search(self, kernel):
        h, w = kernel.shape
        n = h*w
        a = kernel.astype(np.int64)
        b = int(a.sum())
        denom = int(n*(a*a).sum() - b*b)
        check(denom > 0, "flat kernel")
        x = windows(self.sums, w, h)
        xx = windows(self.squares, w, h)
        # The circular correlation agrees with the linear correlation on valid starts.
        spectrum = np.fft.rfft2(a, s=self.pixels.shape, axes=(0, 1))
        raw = np.fft.irfft2(self.spectrum * spectrum.conj(), s=self.pixels.shape, axes=(0, 1))
        raw = raw[:x.shape[0], :x.shape[1]]
        xy = np.rint(raw)
        check(np.max(np.abs(xy - raw)) < 1e-3, "FFT integer recovery")
        xy = xy.astype(np.int64)
        variance = n*xx - x*x
        valid = variance > 0
        check(valid.any(), "no valid translations")
        corr = np.full(x.shape, -np.inf)
        np.divide(n*xy - b*x, np.sqrt(variance.astype(float)*denom), out=corr, where=valid)
        y, x = map(int, np.unravel_index(np.argmax(corr), corr.shape))
        score = direct(self.pixels[y:y+h, x:x+w], kernel)
        check(score is not None and abs(score-corr[y, x]) < 1e-10, "direct check")
        return x, y, score


def ring(field, view, w, h, x, y):
    # Use the selected center shift exactly. The rest of the view may be clipped.
    left, top = x - w//2, y - h//2
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(field.shape[1], left+2*w), min(field.shape[0], top+2*h)
    a = field[y0:y1, x0:x1]
    b = view[y0-top:y1-top, x0-left:x1-left]
    mask = np.ones(a.shape, dtype=bool)
    mask[y-y0:y-y0+h, x-x0:x-x0+w] = False
    n = int(mask.sum())
    check(a.shape == b.shape and n == a.size-w*h and 0 < n <= 3*w*h, "ring bounds")
    return n, direct(a[mask], b[mask])


def scan(spacing, root, manifest):
    jobs, requested = defaultdict(list), defaultdict(set)
    for i, j in combinations(sorted(spacing), 2):
        spec = geometry(i, j, spacing)
        if spec is None:
            continue
        c, f, ratio, w, h = spec
        jobs[c].append((i, j, f, ratio, w, h))
        requested[f].add((2*w, 2*h))
    images = prepare(root, manifest, spacing, requested)
    total = sum(map(len, jobs.values()))
    print("Dated images", len(images), "eligible pairs", total, flush=True)
    pairs = {}
    for c in sorted(jobs):
        field = Field(images[c][256, 128])
        for i, j, f, ratio, w, h in jobs[c]:
            view = images[f][2*w, 2*h]
            kernel = view[h//2:h//2+h, w//2:w//2+w]
            x, y, score = field.search(kernel)
            n, value = ring(field.pixels, view, w, h, x, y)
            full = 3*w*h
            review = int(score >= .8)
            supported = int(review and 2*n >= full and value is not None and value >= .65)
            pairs[i, j] = dict(i=i, j=j, coarse=c, fine=f, ratio=float(ratio),
                               w=w, h=h, x=x, y=y, center=score, ring_n=n,
                               ring_total=full, ring_fraction=n/full, ring=value,
                               review=review, supported=supported)
            if len(pairs) % 5000 == 0:
                print("Compared", len(pairs), "of", total, flush=True)
    check(len(pairs) == total and all(p["ring"] is not None for p in pairs.values()), "pair count or flat ring")
    return dict(sorted(pairs.items()))


def decisions(meta):
    later = {i for i, r in meta.items() if r["date"] >= "2015-01-01"}
    calls = defaultdict(dict)
    for r in read("results/decisions.csv"):
        if r["setting"] == "calendar":
            i = int(r["id"])
            for name in ("rank", "margin", "anchor"):
                calls[r["method"], name][i] = int(r[name+"_flag"])
    check(len(calls) == 15 and all(set(v) == later for v in calls.values()), "calendar decisions")
    for m, expected in (("texture", {7,169,281}), ("pyramid", {7,254,281})):
        check({i for i in later if meta[i]["label"] == "films" and calls[m, "anchor"][i]} == expected, m)
    return calls, later


def report(meta, pairs):
    # Labels, days, historical links and classifier decisions enter only here.
    calls, later = decisions(meta)
    old = {(int(r["i"]), int(r["j"])) for r in read("../v2/results/links.csv")}
    july = {r["path"]: i for i, r in meta.items() if r["date"] == "2015-07-01"}
    hard = set(july.values()) - {july[r["path"]] for r in read("../v3/results/july.csv") if int(r["flag"])}
    check(len(hard) == 11, "hard cases")
    totals, selected = Counter(), defaultdict(list)
    for i, j in combinations(sorted(meta), 2):
        same = meta[i]["date"] == meta[j]["date"]
        cross = (i in later) != (j in later)
        linked = (i, j) in old
        groups = ["all", "same_day" if same else "different_day"]
        if cross:
            groups.append("cross_calendar")
        if linked:
            groups.append("linked")
        if i in FP and j in FP:
            groups.append("false_alarms")
        if i in hard or j in hard:
            groups.append("hard_incident")
        totals.update(groups)
        if (i, j) in pairs:
            p = pairs[i, j]
            p.update(same_day=int(same), cross_calendar=int(cross), linked=int(linked))
            for g in groups:
                selected[g].append(p)
    summary, special = [], []
    for g in ("all", "same_day", "different_day", "cross_calendar", "linked", "false_alarms", "hard_incident"):
        rows = selected[g]
        best = max(rows, key=lambda p: p["center"])
        summary.append(dict(scope=g, total=totals[g], scored=len(rows), excluded=totals[g]-len(rows),
                            review=sum(p["review"] for p in rows), supported=sum(p["supported"] for p in rows),
                            best_i=best["i"], best_j=best["j"], best_center=best["center"]))
        if g in ("linked", "false_alarms", "cross_calendar"):
            special.extend(dict(scope=g, **p) for p in ([best] if g == "cross_calendar" else rows))
    check(totals["all"] == 61776 and len(selected["false_alarms"]) == 6, "denominators")
    partners = defaultdict(list)
    agreement = []
    for (i, j), p in pairs.items():
        if not p["supported"]:
            continue
        partners[i].append(j)
        partners[j].append(i)
        if i in later and j in later:
            for (model, rule), flags in sorted(calls.items()):
                agreement.append(dict(i=i, j=j, hard_incident=int(i in hard or j in hard), method=model,
                                      rule=rule, flag_i=flags[i], flag_j=flags[j], agree=int(flags[i] == flags[j])))
    cases = []
    for i in sorted(hard):
        for j in sorted(partners[i]) or [None]:
            comp = j in later
            row = dict(id=i, n_partners=len(partners[i]), partner=j, comparable=int(comp))
            for name in ("texture", "pyramid"):
                flags = calls[name, "anchor"]
                row[name+"_anchor"] = flags[i]
                row[name+"_partner"] = flags[j] if comp else None
                row[name+"_agree"] = int(flags[i] == flags[j]) if comp else None
            cases.append(row)
    print("Hard cases with partners", sum(bool(partners[i]) for i in hard), "of 11")
    for r in summary:
        print(r)
    return dict(pairs=list(pairs.values()), review=[r for r in pairs.values() if r["review"]],
                summary=summary, special=special, hard=cases, agreement=agreement)


def self_test():
    rng = np.random.default_rng(505)
    for w, h in ((11, 5), (12, 6)):
        view = rng.integers(0, 256, (2*h, 2*w), dtype=np.uint8)
        kernel = view[h//2:h//2+h, w//2:w//2+w]
        for x, y in ((0, 0), (9, 7), (32-w, 16-h)):
            field = rng.integers(0, 256, (16, 32), dtype=np.uint8)
            field[y:y+h, x:x+w] = kernel
            u, v, score = Field(field).search(kernel)
            check((u, v) == (x, y) and abs(score-1) < 1e-12, "translation")
            n, rho = ring(field, view, w, h, x, y)
            pts = [(field[t, s], view[b, a]) for b, a in np.ndindex(view.shape)
                   if 0 <= (t := y+b-h//2) < 16 and 0 <= (s := x+a-w//2) < 32
                   and not (y <= t < y+h and x <= s < x+w)]
            check(len(pts) == n and abs(rho - np.corrcoef(np.array(pts).T)[0,1]) < 1e-12, "ring mask")
    check(geometry(1, 0, [Fraction(1), Fraction(1)])[0] == 0, "coarse tie")
    check(geometry(0, 1, [Fraction(4), Fraction(1)])[3:] == (32, 16), "4x")
    check(geometry(0, 1, [Fraction(401,100), Fraction(1)]) is None, "over 4x")


def main(root, out):
    check(not out.exists(), "A new output directory is required")
    self_test()
    manifest, meta, scale = inputs()
    pairs = scan(scale, root, manifest)
    tables = report(meta, pairs)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        save(out / (name+".csv"), rows)
    design = dict(inputs=dict(LOCKS, **{"fields.py": digest(Path(__file__))}),
                  outputs={p.name: digest(p) for p in sorted(out.glob("*.csv"))},
                  rows={k: len(v) for k, v in tables.items()})
    (out / "design.json").write_text(json.dumps(design, indent=2, sort_keys=True)+"\n")
    print("Saved", design["rows"], out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("fields.py JPEG_ROOT NEW_OUTPUT_DIR")
    main(*map(Path, sys.argv[1:]))
