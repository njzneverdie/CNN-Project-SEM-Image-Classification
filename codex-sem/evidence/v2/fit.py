"""Build leakage groups and fit one independent film-only AE per date fold."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

from encode import HERE, WEIGHTS, digest, np, tf
sys.path.insert(0, str(HERE.parent))
from run import autoencoder, save_csv, save_json, sha

MANIFEST = HERE.parent / "results/manifest.csv"
DATES = HERE / "dates.csv"
MARKED = "L0_cb76311080eae373b4efd07e317a7543.jpg"
UNMARKED = "L0_f8166b8c791c0f5e8c8e55312dfec8ce.jpg"


def inventory(cache):
    if digest(DATES) != "2506bf1d357b89a3cde44a745b66e76ac41b8b7da7a3f9b064dbef08dbcd25f0":
        raise ValueError("Unreviewed dates")
    if (str(cache["manifest"]) != digest(MANIFEST) or str(cache["weights"]) != WEIGHTS
            or str(cache["encoder"]) != digest(HERE / "encode.py")):
        raise ValueError("Wrong feature cache")
    rows = list(csv.DictReader(MANIFEST.read_text().splitlines()))
    for row, date in zip(rows, csv.DictReader(DATES.read_text().splitlines()), strict=True):
        if row["path"] != date["path"]:
            raise ValueError("Manifest order mismatch")
        row["date"] = date["date"]
    return rows


def edges(data, rows):
    faces = data["thumb"].reshape(len(rows), -1).astype(np.float64)
    similarity = np.corrcoef(faces)
    if not np.isfinite(similarity).all():
        raise ValueError("Blank thumbnail")
    links = {(int(i), int(j)) for i, j in zip(*np.where(np.triu(similarity >= 0.99, 1)))}
    for view in ["wide", "detail", "center"]:
        first = {}
        for i, img in enumerate(data[view]):
            j = first.setdefault(sha(img.tobytes()), i)
            if j != i:
                links.add((j, i))
    paths = [Path(r["path"]).name for r in rows]
    links.add(tuple(sorted((paths.index(MARKED), paths.index(UNMARKED)))))
    return [dict(i=i, j=j, correlation=float(similarity[i,j])) for i,j in sorted(links)]


def partition(rows, links, scheme):
    roots = list(range(len(rows)))

    def find(i):
        while roots[i] != i:
            i = roots[i]
        return i

    for link in links:
        roots[find(link["i"])] = find(link["j"])
    if scheme == "date":
        days = {}
        for i, r in enumerate(rows):
            if r["date"]:
                roots[find(i)] = find(days.setdefault(r["date"], i))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["date"]:
            groups[find(i)].append(i)
    result = {}
    loads = {"films": [0]*4, "porous": [0]*4}
    group_id = lambda group: min(rows[i]["sha256"] for i in group)
    for group in sorted(groups.values(), key=lambda g: (-len(g), group_id(g))):
        label, = {rows[i]["label"] for i in group}
        fold = min(range(4), key=lambda f: (loads[label][f], f if label == "films" else -f))
        loads[label][fold] += len(group)
        for i in group:
            r = rows[i]
            result[i] = dict(path=r["path"], label=label, date=r["date"],
                             group=group_id(group), fold=fold, scheme=scheme)
    if any(min(v) < 1 for v in loads.values()):
        raise ValueError("Empty class in a fold")
    print(scheme, loads, flush=True)
    return [result[i] for i in sorted(result)]


def indices(rows, split, fold):
    assignment = {r["path"]: r["fold"] for r in split}
    parts = defaultdict(list)
    for i, r in enumerate(rows):
        f = assignment.get(r["path"])
        if f is None:
            continue
        if f == fold:
            parts["test"].append(i)
        elif r["label"] == "films":
            parts["cal" if f == (fold+1) % 4 else "train"].append(i)
    return {k: np.array(v) for k,v in parts.items()}


def main(cache, out):
    data = np.load(cache)
    rows = inventory(data)
    out.mkdir(parents=True, exist_ok=False)
    links = edges(data, rows)
    save_csv(out/"links.csv", links)
    splits = {s: partition(rows, links, s) for s in ["date", "image"]}
    save_csv(out/"splits.csv", splits["date"] + splits["image"])
    inputs = [HERE/p for p in ["PROTOCOL.md", "AMENDMENT.md", "dates.csv", "fit.py", "encode.py"]]
    inputs += [HERE.parent/"run.py", MANIFEST, out/"splits.csv", out/"links.csv"]
    save_json(out/"design.json", dict(sha256={p.name:digest(p) for p in inputs},
              features={k:sha(data[k].tobytes()) for k in data.files}, seed=42, epochs=15))
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.experimental.enable_op_determinism()
    img = data["wide"].astype("float32") / 255
    x = np.stack(np.split(img, 2, axis=2), axis=1)[...,None]
    history, fitted, errors = [], [], []
    for f in range(4):
        ix = indices(rows, splits["date"], f)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        rng = np.random.default_rng(42)
        model = autoencoder()
        train = x[ix["train"]].reshape(-1,64,64,1)
        for epoch in range(1,16):
            order = rng.permutation(len(train))
            model.reset_metrics()
            for start in range(0,len(train),32):
                b = train[order[start:start+32]]
                loss = float(model.train_on_batch(b,b))
            history.append(dict(fold=f, epoch=epoch, train_mse=loss))
            print(history[-1], flush=True)
        fitted.append(dict(fold=f, train=len(ix["train"]), cal=len(ix["cal"]), test=len(ix["test"]),
                           weights=sha(b"".join(w.tobytes() for w in model.get_weights()))))
        for role in ["cal","test"]:
            ids = ix[role]
            for start in range(0, len(ids),16):
                which = ids[start:start+16]
                b = x[which].reshape(-1,64,64,1)
                e = ((b-model(b, training=False).numpy())**2).mean((1,2,3),dtype=np.float64)
                for i, (left,right) in zip(which, e.reshape(-1,2), strict=True):
                    errors.append(dict(fold=f,role=role,path=rows[i]["path"],left=left,right=right))
    save_csv(out/"epochs.csv",history)
    save_csv(out/"models.csv",fitted)
    save_csv(out/"tiles.csv",errors)


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
