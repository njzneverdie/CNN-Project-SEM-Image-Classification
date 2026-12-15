"""Single-image scalar controls on reviewed SEM-02 strips, independent of dates and labels."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WIDTHS=(3,9,27)


def box(x,w):
    y=np.pad(x.astype(np.float64),((1,0),(1,0))).cumsum(0).cumsum(1)
    return (y[w:,w:]-y[w:,:-w]-y[:-w,w:]+y[:-w,:-w])/(w*w)


def sliding(a,w,maximum):
    # Reduce prefix and suffix extrema in blocks for edge-padded sliding windows.
    op=np.maximum if maximum else np.minimum
    for axis in (0,1):
        b=np.moveaxis(a,axis,-1)
        h,n=b.shape
        padded=np.pad(b,((0,0),(w//2,w//2+(-(n+w-1))%w)),mode="edge")
        blocks=padded.reshape(h,-1,w)
        left=op.accumulate(blocks,axis=-1).reshape(h,-1)
        right=op.accumulate(blocks[:,:,::-1],axis=-1)[:,:,::-1].reshape(h,-1)
        a=np.moveaxis(op(right[:,:n],left[:,w-1:w-1+n]),-1,axis)
    return a


def close(x,w):
    return sliding(sliding(x,w,True),w,False)


def describe(x):
    high=np.percentile(x,95)
    denom=max(high,1.0)
    d=dict(white=high,dark=float(np.mean(x<high/2)))
    for w in WIDTHS:
        y=box(x,w)
        filled=close(y,5*w)
        if np.any(filled<y):
            raise ValueError("Closing below original")
        d[f"thick{w}"]=np.mean(np.maximum(0,1-y/denom)**2)
        d[f"local{w}"]=np.mean(((filled-y)/denom)**2)
    for key in ("thick","local"):
        d[key]=float(np.mean([d[f"{key}{w}"] for w in WIDTHS]))
    return d


def check():
    from numpy.lib.stride_tricks import sliding_window_view as windows
    a=np.random.default_rng(5).integers(0,256,size=(27,39))
    for w in (3,9,27):
        b=windows(a,(w,w)).mean(axis=(2,3))
        np.testing.assert_allclose(b,box(a,w),rtol=0,atol=1e-13)
        n=5*w
        o=windows(np.pad(b,n//2,mode="edge"),(n,n)).max(axis=(2,3))
        c=windows(np.pad(o,n//2,mode="edge"),(n,n)).min(axis=(2,3))
        np.testing.assert_array_equal(c,close(b,n))
    flat=describe(np.full((32,40),125))
    assert flat["dark"]==flat["local"]==flat["thick"]==0
    print("Box means, closing, flat image and edge checks passed.")


def main(base,out):
    check()
    with np.load(base,allow_pickle=False) as data:
        x=data["detail"]
    old=json.loads((ROOT/"v2/results/design.json").read_text())["features"]
    if sha256(x.tobytes()).hexdigest()!=old["detail"]:
        raise ValueError("Unreviewed pixel cache")
    dated={r["path"] for r in csv.DictReader((ROOT/"v2/results/splits.csv").open()) if r["scheme"]=="date"}
    manifest=list(csv.DictReader((ROOT/"results/manifest.csv").open()))
    records=[dict(id=i,**describe(x[i])) for i,r in enumerate(manifest) if r["path"] in dated]
    if len(records)!=352:
        raise ValueError("Missing images")
    with out.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=records[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print("Recorded",len(records),"independent grayscale summaries.")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
