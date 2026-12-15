"""Recheck registration from pixels and measure alignment on local residuals."""
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def correlation(a, b):
    if a.size < 2:
        return None
    x, y = a - a.mean(), b - b.mean()
    scale = np.sqrt(np.sum(x*x)*np.sum(y*y))
    return float((x*y).sum()/scale) if scale else None


def total(a, h=5, w=5):
    # Running sums along the two axes separately.
    prefix = np.pad(a, ((0,0),(1,0))).cumsum(axis=1)
    horizontal = prefix[:,w:] - prefix[:,:-w]
    vertical = np.pad(horizontal, ((1,0),(0,0))).cumsum(axis=0)
    return vertical[h:,:] - vertical[:-h,:]


def verify_peak(a, b, target):
    h,w = b.shape
    shape = (a.shape[0]+h-1, a.shape[1]+w-1)
    filt = b[::-1,::-1] - b.mean()
    conv = np.fft.ifft2(np.fft.fft2(a, s=shape)*np.fft.fft2(filt, s=shape)).real
    numerator = conv[h-1:a.shape[0], w-1:a.shape[1]]
    sq = total(a*a,h,w) - total(a,h,w)**2 / b.size
    score = np.full_like(sq,-np.inf)
    np.divide(numerator, np.sqrt(np.maximum(sq,0)*(filt*filt).sum()), where=sq>0, out=score)
    check(abs(float(score.max())-target) < 1e-8, "Not a maximum")


def residuals(a, b, mask):
    # Boundary positions with any filter tap outside the region are excluded.
    u, v = (p[2:-2,2:-2] * 25 - total(p) for p in (a,b))
    good = total(mask.astype(int)) == 25
    both = good & good[::-1,::-1]
    return dict(n=int(good.sum()), corr=correlation(u[good],v[good]),
                shared=int(both.sum()), upright=correlation(u[both],v[both]),
                reversed=correlation(u[both],v[::-1,::-1][both]))


def audit(root, folder, out):
    check(not out.exists(),"New output file required")
    for name, value in json.loads((folder/"design.json").read_text())["outputs"].items():
        check(sha256((folder/name).read_bytes()).hexdigest()==value, name)
    manifest = read(HERE.parent/"results/manifest.csv")
    meta = {int(r["id"]):r for r in read(HERE/"magnification.csv")}
    p = {i:Fraction(int(r["scale_nm"]),int(r["bar_px"])) for i,r in meta.items()}
    rows = read(folder/"pairs.csv")
    lookup = {(int(r["i"]),int(r["j"])):r for r in rows}
    expected = {(i,j) for i,j in combinations(sorted(p),2) if Fraction(1,4)<=p[i]/p[j]<=4}
    check(len(lookup)==len(rows)==24239 and set(lookup)==expected, "Eligibility")
    old = {(int(r["i"]),int(r["j"])) for r in read(HERE.parent/"v2/results/links.csv")}
    later = read(HERE/"cases.csv")
    errors = {int(r["id"]) for r in later if r["label"]=="films" and
              "1" in [r["texture_anchor"],r["pyramid_anchor"]]}
    hard = {int(r["id"]) for r in later if r["hard"]=="1"}
    check(len(errors)==4 and len(hard)==11,"Historical groups")
    sizes = defaultdict(set)
    geometry = {}
    for i,j in sorted(lookup):
        c,f = (i,j) if p[i]>=p[j] else (j,i)
        w,h = [int(k*p[f]/p[c]+Fraction(1,2)) for k in (128,64)]
        geometry[i,j] = c,f,w,h
        sizes[c].add((256,128))
        sizes[f].add((2*w,2*h))
    views = {}
    for i, dims in sizes.items():
        file = root / manifest[i]["path"]
        check(sha256(file.read_bytes()).hexdigest()==manifest[i]["sha256"], "JPEG identity")
        with Image.open(file) as im:
            pixels = np.asarray(im.convert("L"))[32:544,:1023]
        for size in dims:
            views[i,size] = np.asarray(Image.fromarray(pixels).resize(size,Image.Resampling.LANCZOS))
    results = []
    for (i,j),(c,f,w,h) in geometry.items():
        r = lookup[i,j]
        check([int(r[k]) for k in ("coarse","fine","w","h")]==[c,f,w,h] and
              float(r["ratio"])==float(p[c]/p[f]),"Spacing")
        x,y = int(r["x"]), int(r["y"])
        check(0<=x<=256-w and 0<=y<=128-h,"Invalid translation")
        img, template = views[c,(256,128)], views[f,(2*w,2*h)]
        xi, yi = np.arange(2*w)+x-w//2, np.arange(2*h)+y-h//2
        u, v = np.flatnonzero((xi>=0)&(xi<256)), np.flatnonzero((yi>=0)&(yi<128))
        a = img[np.ix_(yi[v],xi[u])].astype(float)
        b = template[np.ix_(v,u)].astype(float)
        mask = ((u>=w//2)&(u<w//2+w))[None,:] & ((v>=h//2)&(v<h//2+h))[:,None]
        center = correlation(a[mask],b[mask])
        ring = correlation(a[~mask],b[~mask])
        n = int((~mask).sum())
        check(abs(center-float(r["center"]))<1e-10 and abs(ring-float(r["ring"]))<1e-10,
              f"Pixel correlation {i} {j}")
        check(n==int(r["ring_n"]) and 3*w*h==int(r["ring_total"]) and n/(3*w*h)==float(r["ring_fraction"]),
              "Coverage")
        same = meta[i]["date"]==meta[j]["date"]
        cross = (meta[i]["date"]<"2015") != (meta[j]["date"]<"2015")
        linked = (i,j) in old
        review = center>=.8
        support = review and n*2>=3*w*h and ring>=.65
        flags = [review,support,same,cross,linked]
        check(flags==[int(r[k]) for k in ("review","supported","same_day","cross_calendar","linked")],"Flags")
        fp = i in errors and j in errors
        if not (review or fp or linked):
            continue
        verify_peak(img.astype(float),b[mask].reshape(h,w),center)
        row = dict(i=i,j=j,fp=int(fp),linked=int(linked),cross=int(cross),same=int(same),
                   hard=int(i in hard or j in hard),supported=int(support),
                   coarse_fraction=a.size/img.size,fine_fraction=b.size/template.size,
                   center=center,ring=ring)
        for key,region in (("core",mask),("outer",~mask)):
            row.update({key+"_"+k:value for k,value in residuals(a,b,region).items()})
        results.append(row)
    with out.open("x",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=results[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Verified",len(rows),"pixel alignments and",len(results),"linear convolution peaks.")


if __name__ == "__main__":
    audit(*map(Path,sys.argv[1:]))
