"""Frozen, per-image featurization. No SEM fitting or per-cohort normalization."""
import csv
import hashlib
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import numpy as np
from PIL import Image
import tensorflow as tf

HERE = Path(__file__).resolve().parent
WEIGHTS = "9617109a16463f250180008f9818336b767bdf5164315e8cd5761a8c34caa62a"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def featurize(model, images):
    batches = []
    for i in range(0, len(images), 12):
        x = tf.convert_to_tensor(images[i:i+12, :, :, None], dtype=tf.float32)
        x = tf.image.resize(x, [192, 384], method="bilinear")
        batches.append(model(tf.repeat(x / 127.5 - 1, 3, axis=-1), training=False).numpy())
        if i % 120 == 0:
            print(images.shape, i, batches[-1].shape, flush=True)
    maps = np.concatenate(batches)
    local = [tile.mean((1, 2)) for row in np.array_split(maps, 2, axis=1)
             for tile in np.array_split(row, 4, axis=2)]
    return unit(maps.mean((1, 2))), unit(np.stack(local, axis=1))


def main(root, cache):
    if cache.exists():
        raise FileExistsError(cache)
    cache.parent.mkdir(exist_ok=True, parents=True)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    weights = tf.keras.utils.get_file(
        "inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5",
        "https://storage.googleapis.com/tensorflow/keras-applications/inception_v3/"
        "inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5",
        file_hash=WEIGHTS, hash_algorithm="sha256", cache_subdir="models")
    backbone = tf.keras.applications.InceptionV3(include_top=False, weights=str(weights),
                                                input_shape=(192, 384, 3))
    model = tf.keras.Model(backbone.input, backbone.get_layer("mixed7").output)
    model.trainable = False
    manifest = HERE.parent / "results/manifest.csv"
    rows = list(csv.DictReader(manifest.read_text().splitlines()))
    if len(rows) != 472 or digest(manifest) != "23da75ce7c22467ba9061cbbed3c2301f62b2dfa1c429d8a42f5c56f36e39177":
        raise ValueError("Changed SEM-01 inventory")
    data = {k: [] for k in ["thumb", "wide", "detail", "center"]}
    for row in rows:
        file = root / row["path"]
        if digest(file) != row["sha256"]:
            raise ValueError(file)
        with Image.open(file) as img:
            gray = img.convert("L")
        strip = gray.crop((0, 32, 1023, 544))
        for name, src, size in [
            ("thumb", gray.crop((0, 0, 1023, 576)), (128, 72)),
            ("wide", strip, (128, 64)), ("detail", strip, (384, 192)),
            ("center", strip.crop((255, 0, 767, 512)), (64, 64)),
        ]:
            data[name].append(np.array(src.resize(size, Image.Resampling.LANCZOS)))
    data = {k: np.stack(v) for k, v in data.items()}
    data["global_low"], data["local"] = featurize(model, data["wide"])
    data["global_high"], _ = featurize(model, data["detail"])
    with cache.open("xb") as stream:
        np.savez(stream, **data, manifest=digest(manifest), encoder=digest(Path(__file__)),
                 weights=WEIGHTS)
    print("Wrote", cache)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
