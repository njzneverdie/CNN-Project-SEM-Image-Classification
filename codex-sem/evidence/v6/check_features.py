"""Audit SEM-06 numerical components from archived features, without the scorer or TensorFlow."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import csv
import json
import math
import os
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
V5 = HERE.parent / "v5"
sys.path.insert(0, str(V5))
import check_embeddings as previous

GENERATORS = ("texture", "pyramid", "early", "middle", "late")
TILE = ("tile_quartile", "tile_mean", "tile_max")
METHODS = GENERATORS + TILE + ("centered", "day_axis")
PROTOCOL = "dfaa3d72adc9e5e06b3527416f6139f821bd223a8ffd1988b49d9a86a699e727"
V5_DESIGN = "81c303256d828c1aa6921ba31d1b17cfe4d2a8b6cefc4d67fdced03a0a6bd035"
TILE_DIGEST = "2f515d85731f9215a1a454989571631de91faed657018f4ce70d32b65e9ff0e7"
TOL = 1e-10


def check(ok, context):
    if not ok:
        raise ValueError(context)


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def load_scores(folder):
    design = json.loads((folder/"design.json").read_text())
    check(sha(HERE/"PROTOCOL.md") == PROTOCOL == design["inputs"]["PROTOCOL.md"], "Protocol")
    check(sha(V5/"results/design.json") == V5_DESIGN == design["inputs"]["../v5/results/design.json"],
          "Prior feature list")
    check(design["primary"] == "tile_quartile" and design["unavailable"] == ["2013-09-30"], "Scope")
    check(sha256(json.dumps(design["tiles"], sort_keys=True).encode()).hexdigest() == TILE_DIGEST,
          "Tile archive fingerprint")
    file = folder/"components.csv"
    check(sha(file) == design["outputs"][file.name], "Components fingerprint")
    scores = {}
    with file.open(newline="") as fp:
        rows = csv.DictReader(fp, strict=True)
        check(rows.fieldnames == "omitted method cal role id score".split(), "Header")
        for r in rows:
            k = r["omitted"], r["method"], int(r["cal"]), r["role"], int(r["id"])
            v = float(r["score"])
            check(None not in r and k not in scores and math.isfinite(v), ("Invalid score", k))
            scores[k] = v
    check(len(scores) == 20664, "Component count")
    return scores, design["tiles"]


def schedule():
    previous.check_inputs(V5/"results", False)
    dates, plans = previous.schedule(V5/"results")
    return dates, [plans["calendar",0,c] for c in range(3)]


def rounds(dates, plans):
    """Reconstruct separate source-positive query roles before accessing scores."""
    film_days = sorted({dates[i] for part in plans for i in part["cal"]})
    for omitted in ["none"] + film_days:
        removed = {i for i,d in dates.items() if d == omitted}
        if any(not (part["cal"] - removed) for part in plans):
            check(omitted == "2013-09-30", "Unexpected empty calibration")
            continue
        for c, part in enumerate(plans):
            neg = part["films"] - removed
            pos = part["porous"]
            by_date = defaultdict(set)
            for i in pos:
                by_date[dates[i]].add(i)
            check(len(by_date) == 2, "Source positive dates")
            batches = [("cal", part["cal"]-removed, pos), ("test", part["test"], pos)]
            batches += [("porous", group, pos-group) for group in by_date.values()]
            for role, group, bank in batches:
                check(len(neg) >= 5 and len(bank) >= 5 and not (neg & bank), "Reference count")
                check(not ({dates[i] for i in group} & {dates[i] for i in neg | bank}), "Same day")
                yield omitted, c, role, sorted(group), sorted(neg), sorted(bank)


def normalized(a):
    norm = np.sqrt(np.einsum("...k,...k->...", a, a))
    check(np.isfinite(norm).all() and np.all(norm > 0), "Cannot normalize")
    return a / norm[...,None]


def squared(a, b):
    delta = a - b
    return np.einsum("...k,...k->...", delta, delta)


def tile_minima(query, refs):
    """Search 16 candidates in each parent. Return directly measured squared distances."""
    count, width = query.shape[1:]
    q = np.asarray(query, dtype=np.float64).reshape(-1, width)
    norm_q = np.einsum("ij,ij->i", q, q)
    output = np.empty((len(q),len(refs)))
    for start in range(0,len(refs),12):
        block = np.asarray(refs[start:start+12], dtype=np.float64)
        flat = block.reshape(-1,width)
        # For a fixed query, maximize 2 <q,r> - ||r||^2. Re-evaluate the winner
        # by direct subtraction. At most 12 query and 12 reference parents at once.
        gains = (2 * (flat @ q.T) - np.einsum("ij,ij->i", flat, flat)[:,None])
        winners = gains.reshape(len(block),count,-1).argmax(axis=1)
        for j, selected in enumerate(winners):
            d2 = squared(q, block[j,selected])
            expected = norm_q - gains[j*count+selected,np.arange(len(q))]
            check(np.max(np.abs(expected-d2)) < 1e-10, "Direct tile distance")
            output[:,start+j] = d2
    return output.reshape(len(query),count,len(refs))


def image_distances(ids, data, allowed):
    size = max(ids)+1
    result = {}
    for name, vec in data.items():
        matrix = np.full((size,size), np.nan)
        for i in ids:
            eligible = sorted(allowed[i])
            matrix[i,eligible] = squared(vec[i], vec[eligible])
        result[name] = matrix
    return result


def tile_distances(ids, zoom, expected, allowed):
    # Keep only early parents resident. Stream the query chunks from the checked files.
    refs = {}
    chunks = []
    used = set.union(*allowed.values())
    check(len(used)==145, "Unexpected historical parents")
    for start in range(0,len(ids),12):
        batch = ids[start:start+12]
        file = zoom/f"level4-{start:03}.npz"
        chunks.append((batch,file))
        with np.load(file,allow_pickle=False) as z:
            blocks = z["tiles"]
            check(np.array_equal(z["ids"],batch) and blocks.shape==(len(batch),16,6208), file.name)
            check(previous.array_hash(blocks) == expected[file.name] == str(z["sha"]), file.name)
            for i, x in zip(batch,blocks,strict=True):
                if i in used:
                    refs[i] = x.copy()
    check(set(refs)==used, "Incomplete bank")
    size = max(ids)+1
    result = np.full((size,16,size), np.nan)
    for batch,file in chunks:
        with np.load(file,allow_pickle=False) as z:
            tiles = z["tiles"]
            check(np.array_equal(z["ids"],batch) and previous.array_hash(tiles)==expected[file.name],
                  "Query file changed")
        same_bank = defaultdict(list)
        for slot,i in enumerate(batch):
            same_bank[tuple(sorted(allowed[i]))].append(slot)
        for bank,slots in same_bank.items():
            distances = tile_minima(tiles[slots],[refs[i] for i in bank])
            for slot,d in zip(slots,distances,strict=True):
                result[batch[slot]][:,list(bank)] = d
    print("Measured",sum(map(len,allowed.values())),"eligible parent pairs",flush=True)
    return result


def ratio(negative, positive):
    # Work with squared distances and full sorting, then take half the log difference.
    for values in (negative,positive):
        check(values.shape[-1]>=5 and np.all(np.isfinite(values)) and np.all(values>=0), "Invalid bank")
    a,b = (np.sort(values,axis=-1)[...,4] for values in (negative,positive))
    check(np.all(a>0) and np.all(b>0) and np.isfinite(a+b).all(), "Invalid fifth distance")
    return (np.log(a)-np.log(b))*0.5


def centers(x, neg, pos, dates):
    # One inverse-frequency weight per image. Every reference date has equal total weight.
    def center(bank):
        sizes = Counter(dates[i] for i in bank)
        weights = [1/sizes[dates[i]] for i in bank]
        return np.average(x[bank],axis=0,weights=weights)
    f, p = center(neg), center(pos)
    return 0.5*f + 0.5*p, normalized(p-f)


def values(query, neg, pos, dates, raw, matrices, tiles, full):
    result = {}
    for name in GENERATORS if full else ("texture",):
        dist = matrices[name]
        result[name] = ratio(dist[np.ix_(query,neg)],dist[np.ix_(query,pos)])
    d = tiles[query]
    ratios = ratio(d[:,:,neg], d[:,:,pos])
    result["tile_quartile"] = np.partition(-ratios,3,axis=1)[:,3] * -1
    if full:
        result["tile_mean"] = np.array([math.fsum(line)/len(line) for line in ratios])
        result["tile_max"] = np.amax(ratios,axis=1)
        midpoint, axis = centers(raw,neg,pos,dates)
        result["day_axis"] = np.einsum("ij,j->i",raw[query]-midpoint,axis)
        a,b = normalized(raw[neg]-midpoint), normalized(raw[pos]-midpoint)
        result["centered"] = np.asarray([ratio(squared(q,a),squared(q,b))
                                         for q in normalized(raw[query]-midpoint)])
    return result


def validate(scores, plans, dates, raw, matrices, tiles):
    maximum = defaultdict(float)
    counts = Counter()
    for removed, c, role, q, neg, pos in rounds(dates,plans):
        reconstructed = values(q,neg,pos,dates,raw,matrices,tiles,removed=="none")
        for method in METHODS if removed=="none" else ("texture","tile_quartile"):
            for i, estimate in zip(q,reconstructed[method],strict=True):
                k = removed, method, c, role, i
                check(k in scores, ("Missing",k))
                actual = scores.pop(k)
                err = abs(actual-estimate)
                check(math.isfinite(err) and err<=TOL, ("Score mismatch",k,actual,estimate))
                maximum[method] = max(maximum[method],float(err))
                counts["main" if removed=="none" else "omitted"] += 1
    check(not scores, "Extra components")
    check(counts=={"main":8660,"omitted":12004},counts)
    print("Verified",dict(counts),"maximum absolute differences",dict(maximum))


def run(base,zoom,folder):
    scores, locks = load_scores(folder)
    dates, plans = schedule()
    ids = np.array(sorted(dates))
    native = previous.base_vectors(base,ids)
    pyramid = previous.zoom_vectors(zoom,ids,native,False)
    known = json.loads((V5/"results/design.json").read_text())["features"]
    check(previous.array_hash(native)==known["texture"] and previous.array_hash(pyramid)==known["pyramid"],
          "Prior representation changed")
    raw = np.full((max(ids)+1,6208),np.nan)
    raw[ids] = native
    pool = np.full_like(raw,np.nan)
    pool[ids] = pyramid
    representations = {"texture":raw, "pyramid":pool}
    boundaries = (0, 2*288, 2*(288+768), 2*(288+768+2048))
    for j,name in enumerate(("early","middle","late")):
        subset = raw[:,boundaries[j]:boundaries[j+1]].copy()
        subset[ids] = normalized(subset[ids])
        representations[name] = subset
    allowed = defaultdict(set)
    for omitted, _, _, group, neg, pos in rounds(dates,plans):
        if omitted=="none":
            for i in group:
                allowed[i].update(neg+pos)
    check(set(allowed)==set(ids), "Queries missing")
    matrices = image_distances(ids,representations,allowed)
    del representations, pool, pyramid, native, subset
    tiles = tile_distances(ids,zoom,locks,allowed)
    validate(scores,plans,dates,raw,matrices,tiles)


def unit_tests():
    rng = np.random.default_rng(6917)
    # Include a partly filled reference chunk, a duplicate tile, and non-unit norms.
    q = rng.normal(size=(3,16,14))
    refs = rng.normal(size=(17,16,14))
    refs[0] = q[0,0]
    measured = tile_minima(q,list(refs))
    direct = np.min(np.sum((q[:,:,None,None,:]-refs[None,None,:,:,:])**2,axis=-1),axis=-1)
    np.testing.assert_allclose(measured,direct,rtol=0,atol=1e-12)
    hand = np.array([0.,4.,9.,1.,16.,36.])
    check(abs(ratio(hand,hand*4)+math.log(2))<1e-12,"Log ratio")
    dates = ["a","a","a","b","c","d","d"]
    x = np.array([[1,0],[1,0],[1,0],[3,0],[0,2],[0,4],[0,4]],dtype=float)
    mid,line = centers(x,[0,1,2,3],[4,5,6],dates)
    np.testing.assert_allclose(mid,[1,1.5],rtol=0,atol=1e-14)
    np.testing.assert_allclose(line,np.array([-2,3])/math.sqrt(13),rtol=0,atol=1e-14)
    check(not np.allclose(mid,(x[:4].mean(axis=0)+x[4:].mean(axis=0))/2),"Day weights")
    for bad in (np.zeros(7),np.array([1,2,3,4,np.nan,5.,np.nan])):
        try:
            ratio(bad,hand)
        except ValueError:
            continue
        raise ValueError("Invalid fifth distance accepted")
    print("Synthetic tile, fifth neighbor, log ratio, and day-weight tests passed.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("zoom",type=Path)
    parser.add_argument("results",type=Path)
    args = parser.parse_args()
    unit_tests()
    run(args.base,args.zoom,args.results)
