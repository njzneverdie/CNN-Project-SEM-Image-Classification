"""Controlled test-only transformations, with restartable local checkpoints."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image,ImageFilter
from contrast import describe

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CONDITIONS=("identity","minus20","plus20","gamma08","gamma125","blur","rotate180")


def transform(img,op):
    if op=="identity":
        return img
    if op=="blur":
        return img.filter(ImageFilter.GaussianBlur(radius=1.5))
    if op=="rotate180":
        return img.transpose(Image.Transpose.ROTATE_180)
    x=np.arange(256,dtype=float)
    if op in ("minus20","plus20"):
        y=np.clip(x+(20 if op=="plus20" else -20),0,255)
    elif op in ("gamma08","gamma125"):
        y=np.rint(255*(x/255)**(0.8 if op=="gamma08" else 1.25))
    else:
        raise ValueError("Unknown transformation")
    return img.point(y.astype(int).tolist())


def crops(img):
    yield np.asarray(img.resize((384,192),Image.Resampling.LANCZOS))
    big=img.resize((1024,512),Image.Resampling.LANCZOS)
    for n in (2,4):
        w,h=1024//n,512//n
        for row in range(n):
            for col in range(n):
                x,y=col*w,row*h
                patch=big.crop((x,y,x+w,y+h))
                yield np.asarray(patch.resize((384,192),Image.Resampling.LANCZOS))


def fingerprint(arrays):
    h=sha256()
    for name in ("ids","texture","pyramid","local","pixel_digest"):
        h.update(arrays[name].tobytes())
    return h.hexdigest()


def verify_pixels():
    ramp=np.tile(np.arange(256,dtype=np.uint8),(16,1))
    sample=Image.fromarray(ramp)
    for op in CONDITIONS:
        a=np.asarray(transform(sample,op))
        if a.shape!=ramp.shape or a.dtype!=np.uint8:
            raise ValueError(op)
        if op=="rotate180":
            np.testing.assert_array_equal(a,ramp[::-1,::-1])
        elif op=="identity":
            np.testing.assert_array_equal(a,ramp)
        elif op=="blur":
            # A uint8 linear ramp can round back to itself. A hard step must soften.
            step=(ramp>=128).astype(np.uint8)*255
            b=np.asarray(transform(Image.fromarray(step),op))
            assert 0<b[0,127]<b[0,128]<255 and b[0,0]==0 and b[0,-1]==255
        else:
            assert np.all(np.diff(a.astype(int),axis=1)>=0)
            assert int(a[0,128])=={"plus20":148,"minus20":108,"gamma08":147,"gamma125":108}[op]
    print("Pixel unit checks passed",flush=True)


def encode_batch(tower,ids,manifest,root,op):
    from zoom import embed,unit,digest
    buf,outputs,local,pixels=[],[],[],[]
    for i in ids:
        r=manifest[i]
        file=root/r["path"]
        if digest(file)!=r["sha256"]:
            raise ValueError(file)
        with Image.open(file) as f:
            img=transform(f.convert("L").crop((0,32,1023,544)),op)
        for j,tile in enumerate(crops(img)):
            if j==0:
                pixels.append(sha256(tile.tobytes()).hexdigest())
                local.append(describe(tile)["local"])
            buf.append(tile)
            if len(buf)==12:
                outputs.append(embed(tower,buf))
                buf=[]
    if buf:
        outputs.append(embed(tower,buf))
    x=np.concatenate(outputs).astype(float).reshape(len(ids),21,6208)
    raw=x[:,0]
    pyramid=unit((raw+unit(x[:,1:5].mean(axis=1))+unit(x[:,5:].mean(axis=1)))/3)
    return dict(ids=ids,texture=raw,pyramid=pyramid,local=np.array(local),pixel_digest=np.array(pixels))


def query_ids():
    fp=ROOT/"v4/forward/roles.csv"
    if sha256(fp.read_bytes()).hexdigest()!="2408c00a80c9639a249f63bfec66a8e0bf0768d756dd829dec4be852c220c890":
        raise ValueError("Changed calendar roles")
    ids=sorted({int(r["id"]) for r in csv.DictReader(fp.open())
                if r["setting"]=="calendar" and r["role"]=="test"})
    if len(ids)!=207:
        raise ValueError("Wrong cohort")
    return np.array(ids)


def generate(root,folder,conditions):
    verify_pixels()
    from zoom import model,digest
    manifest=ROOT/"results/manifest.csv"
    if digest(manifest)!="23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177":
        raise ValueError("Changed inventory")
    rows=list(csv.DictReader(manifest.open()))
    ids=query_ids()
    params={n:digest(HERE/n) for n in ("perturb.py","contrast.py","zoom.py","FOLLOW_UP.md")}
    tower=None
    start=time.monotonic()
    for op in conditions:
        out=folder/op
        out.mkdir(parents=True,exist_ok=True)
        lock=out/"params.json"
        design=dict(inputs=params,condition=op,manifest=digest(manifest))
        if lock.exists():
            if json.loads(lock.read_text())!=design:
                raise ValueError("Incompatible cache "+str(out))
        else:
            if any(out.iterdir()):
                raise ValueError("Non-empty cache")
            lock.write_text(json.dumps(design,sort_keys=True,indent=2)+"\n")
        for start_id in range(0,len(ids),12):
            group=ids[start_id:start_id+12]
            p=out/f"batch-{start_id:03}.npz"
            if p.exists():
                with np.load(p,allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["ids"],group)
                    if str(z["digest"])!=fingerprint(z):
                        raise ValueError("Corrupt cache")
                continue
            if tower is None:
                tower=model()
            v=encode_batch(tower,group,rows,root,op)
            for k in ("texture","pyramid"):
                np.testing.assert_allclose(np.linalg.norm(v[k],axis=1),1,atol=1e-6,rtol=0)
            tmp=p.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez(stream,**v,digest=fingerprint(v))
            tmp.replace(p)
            print(op,start_id+len(group),"/",len(ids),"elapsed",round(time.monotonic()-start),flush=True)
        print("Completed",op,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--conditions",nargs="+",choices=CONDITIONS,default=CONDITIONS)
    args=parser.parse_args()
    generate(args.root,args.out,args.conditions)
