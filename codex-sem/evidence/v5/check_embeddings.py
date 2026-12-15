"""Independently reconstruct SEM-05 embedding scores without TensorFlow or the scorer."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median, mean

for var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MANIFEST = ROOT / "results/manifest.csv"
SPLITS = ROOT / "v2/results/splits.csv"
LINKS = ROOT / "v2/results/links.csv"
HISTORY = ROOT / "v4/forward/roles.csv"
LOCKS = {
    MANIFEST: "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177",
    SPLITS: "0ddcd518aa29780e4b03e908e2c38888b72eb6dd2b609a06a0f8a3619cef21ce",
    LINKS: "ba70f2831eaa941703190c438fd62fb749e5e42559a143a5077b02da1c2592b1",
    HISTORY: "2408c00a80c9639a249f63bfec66a8e0bf0768d756dd829dec4be852c220c890",
    HERE / "PROTOCOL.md": "240493c260f35c933784ac36b6296d38cf552ee6cb725b078dcfdd0cad6945a3",
    ROOT / "v4/texture.py": "60dfba7ce669969527ccc521abb3b3d41b0857c58cb3071babb8931a18a83601",
    HERE / "zoom.py": "7325d4f270bfddd0cf0ebfb8837aa46f0c2aa6656dd91c69d99fbb59c63f0dba",
}
TEXTURE = "33755a14dbf8733b15511d1f0a3415f085f1082cd00fc762fb0037fe21f1b7c8"
WEIGHTS = "9617109a16463f250180008f9818336b767bdf5164315e8cd5761a8c34caa62a"
# These dates are taken directly from the SEM-04 calendar audit report.
CAL = ({"2013-09-30"}, {"2013-02-06", "2013-11-22", "2013-12-04"},
       {"2013-07-12", "2013-08-23", "2013-09-24", "2013-11-21"})


def require(ok, note):
    if not ok:
        raise ValueError(note)


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as fp:
        yield from csv.DictReader(fp, strict=True)


def array_hash(x):
    return sha256(x.tobytes(order="C")).hexdigest()


def check_inputs(folder, partial):
    for file, digest in LOCKS.items():
        require(sha256(file.read_bytes()).hexdigest() == digest, f"Source drift {file}")
    audit = json.loads((folder / "design.json").read_text())
    require(audit["partial"] is partial, "Run type")
    for name in ("PROTOCOL.md", "zoom.py", "evaluate.py"):
        require(sha256((HERE / name).read_bytes()).hexdigest() == audit["inputs"][name], name)
    for name in ("roles.csv", "components.csv", "calibration.csv"):
        require(sha256((folder / name).read_bytes()).hexdigest() == audit["outputs"][name], name)
    return audit["features"]


def schedule(folder):
    manifest = {r["path"]: i for i, r in enumerate(read(MANIFEST))}
    dated = {manifest[r["path"]]: r for r in read(SPLITS) if r["scheme"] == "date"}
    field = {manifest[r["path"]]: r["group"] for r in read(SPLITS) if r["scheme"] == "image"}
    require(len(manifest) == 472 and len(dated) == 352 and dated.keys() == field.keys(), "Inventory")
    linked = [(int(r["i"]), int(r["j"])) for r in read(LINKS)
              if int(r["i"]) in dated and int(r["j"]) in dated]
    require(len(linked) == 4 and all(field[i] == field[j] for i, j in linked), "Linked fields")
    days = {i:r["date"] for i,r in dated.items()}
    film = {i for i,r in dated.items() if r["label"] == "films"}
    early = {i for i,d in days.items() if d < "2015-01-01"}
    require(len(film) == 231 and len(early & film) == 95 and len(early - film) == 50, "Classes")
    require(set.union(*CAL) == {days[i] for i in early & film}, "Calendar dates")
    plans = {}
    for c, subset in enumerate(CAL):
        cal = {i for i in film if days[i] in subset}
        plans["calendar", 0, c] = dict(films=(early & film)-cal, porous=early-film,
                                       cal=cal, test=set(dated)-early)
    for f in range(4):
        test = {i for i,r in dated.items() if int(r["fold"]) == f}
        for c in set(range(4)) - {f}:
            cal = {i for i in film if int(dated[i]["fold"]) == c}
            plans["paired", f, c] = dict(films=film-test-cal, porous=set(dated)-film-test,
                                         cal=cal, test=test)
    roles = {}
    for k, parts in plans.items():
        require(set.union(*parts.values()) == set(dated) and sum(map(len, parts.values())) == 352, k)
        for id_by in (days, field, {i:r["group"] for i,r in dated.items()}):
            sets = [{id_by[i] for i in part} for part in parts.values()]
            require(len(set.union(*sets)) == sum(map(len, sets)), f"Role leakage {k}")
        for role, part in parts.items():
            for i in part:
                roles[k, i] = role, days[i]
    old = {(("calendar",0,int(r["cal"])),int(r["id"])):(r["role"],r["date"])
           for r in read(HISTORY) if r["setting"] == "calendar"}
    require(old == {k:v for k,v in roles.items() if k[0][0] == "calendar"}, "Changed calendar")
    for r in read(folder / "roles.csv"):
        idx = (key(r), int(r["id"]))
        require(roles.pop(idx, None) == (r["role"],r["date"]), f"Role/ID mismatch {idx}")
    require(not roles, "Missing role")
    print("Verified 5280 role assignments, 15 rotations, dates and linked views.")
    return days, plans


def key(row):
    return row["setting"], int(row["fold"]), int(row["cal"])


def norms(x):
    return np.sqrt(np.einsum("...i,...i->...", x, x))


def check_units(x):
    require(x.dtype == np.float32 and np.isfinite(x).all() and np.min(x) >= 0, "Feature values")
    a = x.astype(float)
    np.testing.assert_allclose(norms(a), 1, rtol=0, atol=1e-6)
    for piece in np.split(a,[288,576,1344,2112,4160],axis=-1):
        np.testing.assert_allclose(norms(piece), 1/math.sqrt(6), rtol=0, atol=1e-6)


def normalized_sum(stack):
    total = np.add.reduce(stack, axis=0, dtype=np.float64)
    norm = norms(total)
    require(np.all(norm > 0), "Degenerate pooled vector")
    return total / norm[:,None]


def base_vectors(base, ids):
    with np.load(base, allow_pickle=False) as z:
        require(str(z["extractor"]) == LOCKS[ROOT / "v4/texture.py"] and str(z["weights"]) == WEIGHTS,
                "Wrong parent extractor or weights")
        x = z["texture"]
    require(x.shape == (472,6208) and array_hash(x) == TEXTURE, "Parent feature hash")
    check_units(x)
    return x[ids].astype(float)


def level(folder, ids, grid):
    want = {f"level{grid}-{start:03d}.npz" for start in range(0,len(ids),12)}
    require({p.name for p in folder.glob(f"level{grid}-*.npz")} == want, f"Grid {grid} chunks")
    pooled = []
    for start in range(0,len(ids),12):
        file = folder / f"level{grid}-{start:03d}.npz"
        chunk = ids[start:start+12]
        with np.load(file, allow_pickle=False) as z:
            require(z["ids"].dtype.kind in "iu" and np.array_equal(chunk,z["ids"]), f"Parent IDs {file}")
            tiles = z["tiles"]
            require(tiles.shape == (len(chunk), grid**2, 6208), f"Tile count {file}")
            require(str(z["sha"]) == array_hash(tiles), f"Tile integrity {file}")
        check_units(tiles)
        pooled.append(normalized_sum(tiles.transpose(1,0,2)))
    result = np.vstack(pooled)
    print("Verified grid", grid, "parents", len(ids), "tiles", len(ids)*grid**2,
          "normalized sum SHA-256", array_hash(result))
    return result


def zoom_vectors(folder, ids, base, partial):
    meta = dict(script=LOCKS[HERE / "zoom.py"], manifest=LOCKS[MANIFEST], weights=WEIGHTS,
                parent=TEXTURE, indices=ids.tolist())
    require(json.loads((folder / "metadata.json").read_text()) == meta, "Zoom provenance")
    two = level(folder,ids,2)
    if partial:
        print("Only 2x2 checkpoints checked. No comparison with final pooled arrays.")
        return None
    four = level(folder,ids,4)
    pyramid = normalized_sum(np.stack((base,two,four)))
    with np.load(folder / "features.npz",allow_pickle=False) as z:
        require(str(z["source"]) == meta["script"] and z["ids"].dtype.kind in "iu"
                and np.array_equal(z["ids"],ids), "Unexpected pooled IDs or generator")
        for k, candidate in (("level2",two),("level4",four),("pyramid",pyramid)):
            exported = z[k]
            require(exported.shape == (352,6208) and exported.dtype == np.float64, k)
            np.testing.assert_allclose(exported,candidate,rtol=0,atol=1e-12,equal_nan=False)
            print(k,"maximum pooling difference",float(np.max(np.abs(exported-candidate))))
        return z["pyramid"]


def pairwise(x,ids):
    # Subtract vectors directly, exploiting symmetry. Only dated IDs have entries.
    result = np.full((472,472), np.nan)
    for j,i in enumerate(ids[:-1]):
        d = norms(x[j+1:]-x[j])
        result[i,ids[j+1:]] = d
        result[ids[j+1:],i] = d
    return result


def score(d,i,films,porous):
    require(len(films)>=5 and len(porous)>=5 and i not in films|porous, "Query in bank or short bank")
    def log5(group):
        v = sorted(d[i,k] for k in group)[4]
        require(v > 0 and math.isfinite(v), "Invalid neighbor")
        return math.log(v)
    return log5(films) - log5(porous)


def percentile(values,p):
    x = sorted(values)
    a,b = divmod((len(x)-1)*p,100)
    return (x[a]*(100-b)+x[min(a+1,len(x)-1)]*b)/100


def expected(d,days,plans):
    components,params = {},{}
    for k,parts in plans.items():
        neg,pos = parts["films"],parts["porous"]
        film_scores = []
        day_scores = defaultdict(list)
        for role in ("positive","cal","test"):
            for i in pos if role == "positive" else parts[role]:
                bank = {j for j in pos if days[j]!=days[i]} if role=="positive" else pos
                require(all(days[j]!=days[i] for j in bank | neg), f"Date overlap {k} {i}")
                s = score(d,i,neg,bank)
                components[k,role,i] = s
                if role=="positive":
                    day_scores[days[i]].append(s)
                elif role=="cal":
                    film_scores.append(s)
        center = mean(median(v) for v in day_scores.values())
        a,b,h = (percentile(film_scores,p) for p in (25,75,95))
        params[k] = dict(n=len(film_scores),q25=a,q75=b,iqr=max(b-a,1e-12),q95=h,
                         maximum=max(film_scores),source_center=center,anchor_cut=(h+max(h,center))/2)
    return components,params


def compare(folder,method,components,params):
    count = Counter()
    err = dict(component=0.,calibration=0.)
    for r in read(folder/"components.csv"):
        if r["method"] != method:
            continue
        idx = key(r),r["role"],int(r["id"])
        require(idx in components, f"Extra component {idx}")
        delta = abs(float(r["score"]) - components.pop(idx))
        require(delta <= 1e-10, f"Score {method} {idx} error {delta}")
        count[r["role"]] += 1
        err["component"] = max(err["component"],delta)
    require(not components and count=={"positive":1239,"cal":788,"test":1677}, "Missing scores")
    for r in read(folder/"calibration.csv"):
        if r["method"] != method:
            continue
        k = key(r)
        require(k in params, f"Extra calibration {k}")
        for col,v in params.pop(k).items():
            delta = abs(float(r[col])-v)
            require(delta<=1e-10, f"Calibration {k} {col} error {delta}")
            err["calibration"] = max(err["calibration"],delta)
    require(not params,"Missing calibration")
    print(method,dict(count),"max abs errors",err)


def main(base,folder,partial,zoom,grid2):
    hashes = check_inputs(folder,partial)
    days,plans = schedule(folder)
    ids = np.array(sorted(days))
    arrays = {"texture":base_vectors(base,ids)}
    if zoom or grid2:
        pooled = zoom_vectors(zoom or grid2,ids,arrays["texture"],partial)
        if not partial:
            arrays["pyramid"] = pooled
    require(set(hashes)==set(arrays)|{"dark","thick","local"}, "Method inventory")
    for name,x in arrays.items():
        require(array_hash(x)==hashes[name], f"Feature digest {name}")
        compare(folder,name,*expected(pairwise(x,ids),days,plans))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("folder",type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--partial",action="store_true")
    mode.add_argument("--zoom",type=Path,help="Zoom folder including all checkpoints")
    parser.add_argument("--grid2",type=Path,help="Optional finished 2x2 checkpoint folder for partial runs")
    args = parser.parse_args()
    if args.grid2 and not args.partial:
        parser.error("--grid2 requires --partial")
    main(args.base,args.folder,args.partial,args.zoom,args.grid2)
