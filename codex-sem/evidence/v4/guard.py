"""Post-hoc calendar stress test. Score all cases including disagreements."""
from fractions import Fraction
from pathlib import Path
import sys
import numpy as np
from study import groups, inventory, read, save, distances, fifth, ROOT
from forward import early_late
import hashlib
import json

POLICIES=("texture","nearer","lbp","agreement")


def descriptor(image):
    x=image.astype(float)
    blocks=[]
    for r in (1,2,4,8):
        h,w=x.shape
        center=x[r:h-r,r:w-r]
        diagonal=r/np.sqrt(2)
        samples=[]
        for u,v in ((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)):
            if u*v==0:
                val=x[r+r*u:h-r+r*u,r+r*v:w-r+r*v]
            else:
                # Separable linear interpolation. Differences preserve exact flat-region ties.
                a=int(diagonal)
                t=diagonal-a
                def at(i,j):
                    return x[r+i*u:h-r+i*u,r+j*v:w-r+j*v]
                left=at(a,a)+t*(at(a,a+1)-at(a,a))
                right=at(a+1,a)+t*(at(a+1,a+1)-at(a+1,a))
                val=left+t*(right-left)
            # Interpolation roundoff on exact ties must not change a bit.
            samples.append(val-center>=-1e-10)
        bits=np.stack(samples)
        transitions=np.count_nonzero(bits!=np.roll(bits,1,axis=0),axis=0)
        codes=np.where(transitions<=2,bits.sum(0),9)
        blocks.append(np.sqrt(np.bincount(codes.ravel(),minlength=10)/codes.size))
    return np.concatenate(blocks)/2


def tested_descriptors(file,ids):
    with np.load(file,allow_pickle=False) as z:
        photos=z["detail"]
    expected=json.loads((ROOT/"v2/results/design.json").read_text())["features"]["detail"]
    if hashlib.sha256(photos.tobytes()).hexdigest()!=expected:
        raise ValueError("Wrong pixels")
    flat=descriptor(np.full((36,40),17))
    np.testing.assert_array_equal(flat.reshape(4,10)[:,8],np.full(4,0.5))
    ramp=np.indices((36,40)).sum(0)
    np.testing.assert_array_equal(descriptor(ramp),descriptor(np.rot90(ramp)))
    np.testing.assert_array_equal(descriptor(ramp),descriptor(ramp*2+5))
    out=np.full((len(photos),40),np.nan)
    for i in sorted(ids):
        out[i]=descriptor(photos[i])
    np.testing.assert_allclose(np.linalg.norm(out[list(ids)],axis=1),1)
    return out


def main(base,cache,out):
    meta,x,_,july,hard,_=inventory(cache)
    lbp=tested_descriptors(base,meta)
    controls={}
    for file,setting in [("v4/results/decisions.csv","paired"),("v4/forward/decisions.csv","calendar")]:
        for r in read(file):
            if r["method"]!="ratio" or r.get("offset","0")!="0" or r.get("setting",setting)!=setting:
                continue
            controls[setting,int(r["id"])]=Fraction(r.get("pooled") or r["rank"])
    records,components,summary=[],[],[]
    rosters=[("paired",f,[(c,*groups(meta,f,f,c)) for c in range(4) if c!=f]) for f in range(4)]
    rosters.append(("calendar",0,list(early_late(meta))))
    for name,fold,parts in rosters:
        over={"texture":[],"lbp":[]}
        votes=[]
        for c,neg,pos,cal,test in parts:
            q=np.r_[cal,test]
            for source,v in (("texture",x["texture"]),("lbp",lbp)):
                df=fifth(distances(v[q],v[neg]))
                dp=fifth(distances(v[q],v[pos]))
                if source=="texture":
                    votes.append(dp[len(cal):]<df[len(cal):])
                ratio=df/np.maximum(dp,1e-12)
                b=(ratio[:len(cal),None]>=ratio[None,len(cal):]).sum(0)
                over[source].append((b,len(cal)))
                for j,i in enumerate(q):
                    components.append(dict(setting=name,fold=fold,cal=c,source=source,id=i,
                                           role="cal" if j<len(cal) else "test",film_d5=df[j],porous_d5=dp[j]))
        for j,i in enumerate(test):
            ranks={k:Fraction(1+sum(int(b[j]) for b,n in pairs),1+sum(n for b,n in pairs))
                   for k,pairs in over.items()}
            if ranks["texture"]!=controls[name,i]:
                raise ValueError("Changed texture ratio rank")
            n=int(np.sum(votes,axis=0)[j])
            a,b=(int(40*ranks[k]<=1) for k in ("texture","lbp"))
            records.append(dict(setting=name,fold=fold,id=i,date=meta[i]["date"],label=meta[i]["label"],
                                texture_rank=ranks["texture"],lbp_rank=ranks["lbp"],votes=n,
                                texture=a,nearer=int(a and n>=2),lbp=b,agreement=a*b))
    for name in ("paired","calendar"):
        rows=[r for r in records if r["setting"]==name]
        pos={r["id"] for r in rows if r["label"]=="porous"}
        neg={r["id"] for r in rows}-pos
        old={r["id"] for r in rows if r["texture"]}
        for method in POLICIES:
            flagged={r["id"] for r in rows if r[method]}
            summary.append(dict(setting=name,method=method,hard=len(flagged&hard),july=len(flagged&july),
                                tp=len(pos&flagged),n_pos=len(pos),fp=len(neg&flagged),n_neg=len(neg),
                                lost=len((old-flagged)&pos),added=len((flagged-old)&pos),
                                removed_fp=len((old-flagged)&neg),added_fp=len((flagged-old)&neg)))
    out.mkdir(parents=True,exist_ok=False)
    save(out/"distances.csv",components)
    save(out/"decisions.csv",records)
    save(out/"summary.csv",summary)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
