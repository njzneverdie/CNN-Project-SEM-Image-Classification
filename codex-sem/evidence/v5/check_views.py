"""Verify crop pixels and parent routing without loading a neural network."""
import argparse
import ast
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = ROOT / "results/manifest.csv"
SPLIT = ROOT / "v2/results/splits.csv"
ROLES = ROOT / "v4/forward/roles.csv"
LOCKS = {
    MANIFEST: "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    SPLIT: "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    ROLES: "2408c00a80c9639a249f63bfec66a8e0bf0768d756dd829dec4be852c220c890",
    HERE / "perturb.py": "aa451754f2e1568e59fd300099d7a47048e192e0264a98edcf0ecf0ec6e0e49b",
    HERE / "zoom.py": "7325d4f270bfddd0cf0ebfb8837aa46f0c2aa6656dd91c69d99fbb59c63f0dba",
    HERE / "contrast.py": "bc6970a2218797d790e393916ac574245f39663b9268840355b54f166370b6e7",
    HERE / "FOLLOW_UP.md": "60589f88ee29eeb8e1aded277ad3f310df434f5edacea20d0a31ce14a727be75",
}
OPS = ("identity", "minus20", "plus20", "gamma08", "gamma125", "blur", "rotate180")
SIZE = (384, 192)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def table(file):
    with file.open(newline="") as fp:
        return list(csv.DictReader(fp))


def roster():
    for path, expected in LOCKS.items():
        require(digest(path) == expected, f"Reviewed source changed: {path.name}")
    manifest = table(MANIFEST)
    dates = {r["path"]:r["date"] for r in table(SPLIT) if r["scheme"]=="date"}
    dated = [i for i,r in enumerate(manifest) if r["path"] in dates]
    ids = [i for i in dated if dates[manifest[i]["path"]] >= "2015-01-01"]
    require((len(manifest),len(dated),len(ids)) == (472,352,207), "Unexpected cohort")
    rows = [r for r in table(ROLES) if r["setting"]=="calendar" and r["role"]=="test"]
    for c in range(3):
        require(sorted(int(r["id"]) for r in rows if int(r["cal"])==c)==ids, "Future IDs")
    return manifest,dated,ids


def source(folder, row):
    file = folder / row["path"]
    require(digest(file)==row["sha256"], f"Changed image {file}")
    with Image.open(file) as image:
        strip = np.asarray(image.convert("L"))[32:544,:1023].copy()
    require(strip.shape==(512,1023), "Source dimensions")
    return strip


def change(x,op):
    if op == "identity":
        return x.copy()
    if op in ("minus20","plus20"):
        delta = {"minus20":-20, "plus20":20}[op]
        return np.clip(x.astype(np.int16)+delta,0,255).astype(np.uint8)
    if op in ("gamma08","gamma125"):
        power = {"gamma08":.8, "gamma125":1.25}[op]
        lut = np.array([round(255 * (i/255)**power) for i in range(256)],dtype=np.uint8)
        return lut[x]
    if op == "rotate180":
        return np.rot90(x,2).copy()
    if op == "blur":
        return np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(1.5)))
    raise ValueError(op)


def resize(x,size):
    # Reconstruct from the contiguous pixel bytes of each individual tile.
    im = Image.frombytes("L", (x.shape[1],x.shape[0]), x.tobytes())
    return np.asarray(im.resize(size,Image.Resampling.LANCZOS))


def split(x,n):
    h,w = x.shape
    cells = x.reshape(n,h//n,n,w//n).transpose(0,2,1,3).reshape(n*n,h//n,w//n)
    # Check reassembly, including internal seams and the four outer edges.
    joined = np.vstack([np.hstack(row) for row in np.split(cells,n)])
    require(np.array_equal(joined,x), "Grid coverage")
    return cells


def reference(strips,grid=None):
    for x in strips:
        if grid is None:
            yield resize(x,SIZE)
        big = resize(x,(1024,512))
        for n in ((grid,) if grid else (2,4)):
            for cell in split(big,n):
                yield resize(cell,SIZE)


class Trace:
    """A unique coordinate per input tile reveals any mistaken parent grouping."""
    def __init__(self, strips, grid=None):
        self.iterator = reference(strips,grid)
        self.count = 0
        self.total = len(strips) * (grid*grid if grid else 21)
        self.first = []

    def embed(self, tower, batch):
        require(len(batch)==min(12,self.total-self.count), "Bad inner batch size")
        out = np.zeros((len(batch),6208),dtype=np.float32)
        for j, actual in enumerate(batch):
            expected = next(self.iterator)
            require(actual.dtype == np.uint8 and np.array_equal(actual, expected),
                    f"Pixel mismatch at position {self.count}")
            if self.count%21 == 0:
                self.first.append(sha256(expected.tobytes()).hexdigest())
            out[j,self.count] = 1
            self.count += 1
        return out

    def finish(self):
        require(self.count==self.total and next(self.iterator,None) is None, "Missing or extra tile")


def production_loop():
    # Run only the hash-pinned cache-miss branch of zoom.build, ending at reshape.
    # Exclude model construction, cache files and all TensorFlow imports.
    module = ast.parse((HERE/"zoom.py").read_text())
    build, = [n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=="build"]
    branch, = [node for node in ast.walk(build) if isinstance(node,ast.If)
               and ast.unparse(node.test)=="file.exists()"]
    body=[]
    for statement in branch.orelse:
        body.append(statement)
        if isinstance(statement,ast.Assign) and ast.unparse(statement.targets[0])=="vectors":
            break
    require(ast.unparse(body[-1]).startswith("vectors = np.concatenate"),"Unexpected zoom loop")
    return compile(ast.Module(body=body,type_ignores=[]),str(HERE/"zoom.py"),"exec")


def check_zoom(folder,manifest,dated):
    loop = production_loop()
    for start in range(0,len(dated),12):
        group = dated[start:start+12]
        strips = [source(folder,manifest[i]) for i in group]
        for n in (2,4):
            trace = Trace(strips,n)
            ns = dict(group=group,manifest=manifest,n=n,root=folder,digest=digest,
                      tower=None,embed=trace.embed,Image=Image,np=np)
            exec(loop,ns)
            trace.finish()
            vectors = ns["vectors"]
            require(vectors.shape==(len(group),n*n,6208), "Zoom shape")
            want = np.arange(trace.total).reshape(len(group),n*n)
            require(np.array_equal(vectors.argmax(axis=2),want), "Zoom parent ID")
    print("Native zoom loop:",len(dated),"parents,",20*len(dated),"tiles verified.",flush=True)


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def check_routing(result,group,trace):
    np.testing.assert_array_equal(result["ids"],group)
    np.testing.assert_array_equal(result["pixel_digest"],trace.first)
    require(result["texture"].shape==result["pyramid"].shape==(len(group),6208),"Batch shape")
    for j in range(len(group)):
        expected = np.zeros(6208)
        start = 21*j
        expected[start] = 1
        np.testing.assert_array_equal(result["texture"][j],expected)
        expected[start+1:start+5] = .5
        expected[start+5:start+21] = .25
        np.testing.assert_allclose(result["pyramid"][j],expected/np.sqrt(3),rtol=0,atol=1e-12)


def check_changes(folder,manifest,ids,production):
    require(tuple(production.CONDITIONS)==OPS and np.array_equal(production.query_ids(),ids),
            "Condition names or IDs")
    ramp = np.tile(np.arange(256,dtype=np.uint8),(20,1))
    step = np.where(ramp<128,0,255).astype(np.uint8)
    for op in OPS:
        for test in (ramp, step):
            np.testing.assert_array_equal(np.asarray(production.transform(Image.fromarray(test),op)),
                                          change(test,op))
    softened = change(step,"blur")
    require(0<softened[0,127]<softened[0,128]<255, "Blur did not soften test edge")
    pixels = {}
    for start in range(0,len(ids),12):
        group = ids[start:start+12]
        strips = [source(folder,manifest[i]) for i in group]
        for op in OPS:
            changed = [change(x,op) for x in strips]
            for strip,expected in zip(strips,changed,strict=True):
                actual = np.asarray(production.transform(Image.fromarray(strip),op))
                require(actual.dtype==np.uint8 and np.array_equal(actual,expected), f"Change {op}")
            trace = Trace(changed)
            fake = SimpleNamespace(embed=trace.embed,unit=unit,digest=digest)
            with patch.dict(sys.modules,{"zoom":fake}),patch.object(production,"describe",lambda x:{"local":0}):
                result = production.encode_batch(None,np.array(group),manifest,folder,op)
            trace.finish()
            check_routing(result,group,trace)
            pixels[op,start] = trace.first
        if start%60==0 or start+len(group)==len(ids):
            print("Verified all seven changes through",start+len(group),"of",len(ids),flush=True)
    print("Perturbation views:",sum(len(v) for v in pixels.values())*21,flush=True)
    return pixels


def first_hashes(folder,manifest,ids):
    """Fast follow-up, without running either production crop path."""
    hashes = {}
    for start in range(0,len(ids),12):
        originals = [source(folder,manifest[i]) for i in ids[start:start+12]]
        for op in OPS:
            hashes[op,start] = [sha256(resize(change(x,op),SIZE).tobytes()).hexdigest()
                                for x in originals]
    print("Digest-only route. Skipped mock routing and zoom tile reconstruction.")
    return hashes


def cache_audit(cache,ids,pixels,strict):
    require(cache.is_dir(), "Missing perturbation directory")
    params = {n:LOCKS[HERE/n] for n in ("perturb.py","contrast.py","zoom.py","FOLLOW_UP.md")}
    total = 0
    for op in OPS:
        folder = cache/op
        names = {f"batch-{i:03d}.npz":i for i in range(0,len(ids),12)}
        files = sorted(folder.glob("*.npz"))
        if folder.exists():
            wanted = dict(inputs=params,condition=op,manifest=LOCKS[MANIFEST])
            require(json.loads((folder/"params.json").read_text())==wanted, "Cache provenance "+op)
        checked = 0
        for file in files:
            require(file.name in names, f"Unexpected batch {file}")
            start = names[file.name]
            parents = ids[start:start+12]
            with np.load(file,allow_pickle=False) as z:
                names_in_order = ("ids","texture","pyramid","local","pixel_digest")
                a = {k:z[k] for k in names_in_order}
                h = sha256(b"".join(v.tobytes() for v in a.values())).hexdigest()
                require(str(z["digest"])==h and a["ids"].dtype.kind in "iu",f"Integrity {file}")
                np.testing.assert_array_equal(a["ids"],parents)
                np.testing.assert_array_equal(a["pixel_digest"],pixels[op,start])
                for k in ("texture","pyramid"):
                    x = a[k]
                    require(x.shape==(len(parents),6208) and np.isfinite(x).all(),k)
                    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,rtol=0,atol=1e-6)
                require(a["local"].shape==(len(parents),) and np.isfinite(a["local"]).all(),"local")
            checked += len(parents)
        total += checked
        print(op, len(files),"/",len(names),"batches,",checked,"/",len(ids),"pixel digests")
    complete = total == len(OPS)*len(ids)
    print("COMPLETE" if complete else "PARTIAL",total,"/",len(OPS)*len(ids),"stored first-tile hashes")
    require(not strict or complete,"Incomplete perturbation cache")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--require-complete",action="store_true")
    parser.add_argument("--digests-only",action="store_true",help="Only check native cache hashes against JPEGs")
    args = parser.parse_args()
    if (args.require_complete or args.digests_only) and not args.cache:
        parser.error("--require-complete and --digests-only require --cache")
    manifest,dated,ids = roster()
    if args.digests_only:
        pixels = first_hashes(args.root,manifest,ids)
    else:
        sys.path.insert(0,str(HERE))
        import perturb
        check_zoom(args.root,manifest,dated)
        pixels = check_changes(args.root,manifest,ids,perturb)
    if args.cache:
        cache_audit(args.cache, ids, pixels, args.require_complete)
    else:
        print("No production checkpoint directory requested. Pixel route only.")


if __name__=="__main__":
    main()
