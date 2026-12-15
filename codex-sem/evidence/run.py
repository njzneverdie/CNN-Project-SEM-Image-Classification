"""SEM-01. Run with a data root and an unused output directory."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import numpy as np
from PIL import Image
import tensorflow as tf

HERE = Path(__file__).resolve().parent
METHODS = ("baseline", "ae")
SEED = 42


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save_csv(file, rows):
    with file.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_json(file, obj):
    with file.open("x") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def inventory(root, out):
    """Integrity checks only. No fitting or predictions during inventory."""
    rows, copies, pixels, inputs = [], [], {}, set()
    for category, label, count, unique in [
        ("Films_Coated_Surface", "films", 308, 303),
        ("Porous_Sponge", "porous", 171, 169),
    ]:
        files = sorted((root / category).glob("*.jpg"))
        if len(files) != count:
            raise ValueError(f"Expected {count} images for {category}, found {len(files)}")
        group = []
        for file in files:
            path = file.relative_to(root).as_posix()
            digest = sha(file.read_bytes())
            with Image.open(file) as img:
                gray = img.convert("L")
            ph = sha(str(gray.size).encode() + gray.tobytes())
            if ph in pixels:
                keep = pixels[ph]
                if keep["label"] != label:
                    raise ValueError(f"Label conflict for {path}")
                copies.append(dict(path=path, retained=keep["path"], sha256=digest))
                continue
            ih = sha(preprocess(gray).tobytes())
            if ih in inputs:
                raise ValueError(f"Unexpected duplicate model input for {path}")
            inputs.add(ih)
            row = dict(path=path, sha256=digest, pixel_sha256=ph, split="test", label=label)
            pixels[ph] = row
            group.append(row)
        if len(group) != unique:
            raise ValueError(f"Unexpected number of unique {label} images")
        group.sort(key=lambda r: r["sha256"])
        if label == "films":
            for i, row in enumerate(group):
                row["split"] = "train" if i < 181 else "val" if i < 242 else "test"
        rows.extend(group)
    save_csv(out / "manifest.csv", rows)
    save_csv(out / "duplicates.csv", copies)
    return rows


def preprocess(gray):
    w, h = gray.size
    s = 4 * min(w, h) // 5
    x, y = (w - s) // 2, (h - s) // 2
    crop = gray.crop((x, y, x + s, y + s))
    return np.asarray(crop.resize((128, 128), Image.Resampling.LANCZOS))


def load(root, rows, split):
    subset = [r for r in rows if r["split"] == split]
    images = []
    for row in subset:
        file = root / row["path"]
        if sha(file.read_bytes()) != row["sha256"]:
            raise ValueError(f"File changed after inventory: {file}")
        with Image.open(file) as img:
            images.append(preprocess(img.convert("L")))
    return subset, np.array(images, dtype=np.float32) / 255


def tiles(x):
    return x.reshape(-1, 2, 64, 2, 64).transpose(0, 1, 3, 2, 4).reshape(-1, 64, 64, 1)


def features(x):
    return np.column_stack((x.mean((1, 2), dtype=np.float64), x.std((1, 2), dtype=np.float64)))


def autoencoder():
    # Companion project, unsupervised_learning_defect_detector_cleaned.ipynb, cell 27.
    layers = tf.keras.layers
    inputs = x = layers.Input((64, 64, 1))
    for channels in (32, 64, 128):
        x = layers.Conv2D(channels, 3, padding="same", activation="relu")(x)
        x = layers.MaxPool2D(2)(x)
    for channels in (128, 64, 32):
        x = layers.Conv2DTranspose(channels, 3, strides=2, padding="same", activation="relu")(x)
    model = tf.keras.Model(inputs, layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x))
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    return model


def errors(model, x):
    results = []
    for start in range(0, len(x), 32):
        batch = x[start:start + 32]
        residual = batch - model(batch, training=False).numpy()
        results.extend(np.square(residual).mean((1, 2, 3), dtype=np.float64))
    return np.array(results).reshape(-1, 4).mean(1)


def fit(train, val, out):
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    model = autoencoder()
    rng = np.random.default_rng(SEED)
    x, v = tiles(train), tiles(val)
    best, history = np.inf, []
    for epoch in range(1, 16):
        order = rng.permutation(len(x))
        model.reset_metrics()
        for start in range(0, len(x), 32):
            batch = x[order[start:start + 32]]
            loss = float(model.train_on_batch(batch, batch))
        mse = float(errors(model, v).mean())
        history.append(dict(epoch=epoch, train_mse=loss, val_mse=mse))
        print(history[-1], flush=True)
        if mse < best:
            best, checkpoint, selected = mse, model.get_weights(), epoch
    model.set_weights(checkpoint)
    save_csv(out / "epochs.csv", history)
    f = features(train)
    center, scale = f.mean(0), f.std(0).clip(min=1e-8)
    lock = dict(epoch=selected, seed=SEED, center=center.tolist(), scale=scale.tolist(),
                weights_sha256=sha(b"".join(w.tobytes() for w in checkpoint)),
                input_sha256={p.name: sha(p.read_bytes()) for p in
                              [Path(__file__), HERE / "PROTOCOL.md", HERE / "requirements.txt",
                               out / "manifest.csv", out / "duplicates.csv"]})

    def score(images):
        z = (features(images) - center) / scale
        return dict(baseline=(z ** 2).sum(1), ae=errors(model, tiles(images)))

    return lock, score


def scored_rows(rows, scores):
    return [dict(path=r["path"], label=r["label"], **{k: float(s[i]) for k, s in scores.items()})
            for i, r in enumerate(rows)]


def summarize(y, scores, thresholds):
    # For each porous/film pair count a correct ordering, giving half credit for ties.
    pairs, result = [], {}
    for method in METHODS:
        s = scores[method]
        gap = s[y, None] - s[~y]
        pairs.append((gap > 0) + 0.5 * (gap == 0))
        flags = s > thresholds[method]
        result[method] = dict(auc=float(pairs[-1].mean()),
                              tp=int(flags[y].sum()), fp=int(flags[~y].sum()),
                              fn=int((~flags[y]).sum()), tn=int((~flags[~y]).sum()),
                              recall=float(flags[y].mean()), fpr=float(flags[~y].mean()))
    result["ae_minus_baseline"] = dict(auc=result["ae"]["auc"] - result["baseline"]["auc"])
    rng = np.random.default_rng(SEED)
    n, m = pairs[0].shape
    draws = []
    for _ in range(2000):
        idx = np.ix_(rng.integers(n, size=n), rng.integers(m, size=m))
        b, a = (pair[idx].mean() for pair in pairs)
        draws.append([b, a, a - b])
    for name, column in zip((*METHODS, "ae_minus_baseline"), np.array(draws).T):
        result[name]["ci95"] = np.quantile(column, [0.025, 0.975]).tolist()
    return result


def failure(rows, thresholds):
    t = thresholds["ae"]
    missed = [r for r in rows if r["label"] == "porous" and r["ae"] <= t]
    false = [r for r in rows if r["label"] == "films" and r["ae"] > t]
    if missed:
        return min(missed, key=lambda r: (r["ae"], r["path"]))
    return min(false, key=lambda r: (-r["ae"], r["path"]), default=None)


def main(root, out):
    out.mkdir(parents=True, exist_ok=False)
    rows = inventory(root, out)
    _, train = load(root, rows, "train")
    validation, val = load(root, rows, "val")
    lock, score = fit(train, val, out)
    vs = score(val)
    save_csv(out / "validation.csv", scored_rows(validation, vs))
    lock["thresholds"] = {k: float(np.quantile(v, 0.95, method="higher")) for k, v in vs.items()}
    save_json(out / "lock.json", lock)
    print("Locked before test", lock, flush=True)

    test, x = load(root, rows, "test")
    scores = score(x)
    results = scored_rows(test, scores)
    save_csv(out / "scores.csv", results)
    y = np.array([r["label"] == "porous" for r in test])
    metrics = summarize(y, scores, lock["thresholds"])
    save_json(out / "metrics.json", metrics)
    save_json(out / "failure.json", failure(results, lock["thresholds"]))
    print(metrics)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
