"""Per-image intensity controls, reusing the exact SEM-02 encoder and field of view."""
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
V2 = HERE.parent/"v2"
sys.path.insert(0, str(V2))
from encode import WEIGHTS, digest, featurize, tf


def equalize(x):
    cdf = np.bincount(x.ravel(), minlength=256).cumsum()
    start = cdf[cdf > 0][0]
    if cdf[-1] == start:
        return x.copy()
    values = 255.0 * (cdf[x] - start) / (cdf[-1] - start)
    return np.rint(values).astype(np.uint8)


def percentile(x):
    lo, hi = np.percentile(x, [1,99])
    if lo == hi:
        return x.copy()
    return np.rint((x.astype(np.float64)-lo) * 255 / (hi-lo)).clip(0,255).astype(np.uint8)


def main(source, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    with np.load(source,allow_pickle=False) as data:
        if (str(data["encoder"]) != digest(V2/"encode.py") or str(data["weights"]) != WEIGHTS
                or str(data["manifest"]) != digest(HERE.parent/"results/manifest.csv")):
            raise ValueError("Stale SEM-02 feature cache")
        imgs, low, original = data["detail"], data["local"], data["global_high"]
    import hashlib
    expected = json.loads((V2/"results/design.json").read_text())["features"]["detail"]
    if hashlib.sha256(imgs.tobytes()).hexdigest()!=expected:
        raise ValueError("Unexpected input images")
    weights = tf.keras.utils.get_file(
        "inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5",
        "https://storage.googleapis.com/tensorflow/keras-applications/inception_v3/"
        "inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5",
        file_hash=WEIGHTS, hash_algorithm="sha256", cache_subdir="models")
    net = tf.keras.applications.InceptionV3(include_top=False,weights=str(weights),
                                             input_shape=(192,384,3))
    model = tf.keras.Model(net.input, net.get_layer("mixed7").output)
    model.trainable = False
    raw, high = featurize(model, imgs)
    np.testing.assert_allclose(raw,original,rtol=0,atol=1e-6)
    representations = dict(raw=raw,local_high=high,local_low=low)
    for name, transform in [("equalized",equalize),("percentile",percentile)]:
        print(name,flush=True)
        representations[name] = featurize(model,np.stack([transform(x) for x in imgs]))[0]
    with output.open("xb") as stream:
        np.savez(stream,**representations,source=digest(Path(__file__)),weights=WEIGHTS,
                 manifest=digest(HERE.parent/"results/manifest.csv"))
    print("Completed",output)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
