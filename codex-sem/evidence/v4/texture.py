"""Fixed per-image feature extraction for the dated SEM study."""
from hashlib import sha256
from pathlib import Path
import sys
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"v2"))
from encode import WEIGHTS, digest, tf, np, unit


def embed(path, dest):
    if dest.exists():
        raise FileExistsError(dest)
    with np.load(path,allow_pickle=False) as base:
        images = base["detail"]
        raw = base["global_high"]
    expected=json.loads((HERE.parent/"v2/results/design.json").read_text())["features"]
    for a,h in [(images,expected["detail"]),(raw,expected["global_high"])]:
        if sha256(a.tobytes()).hexdigest()!=h:
            raise ValueError("Expected the reviewed SEM-02 input and raw embeddings")
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    weights=tf.keras.utils.get_file(
        "inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5",
        "https://storage.googleapis.com/tensorflow/keras-applications/inception_v3/"
        "inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5",
        file_hash=WEIGHTS,hash_algorithm="sha256",cache_subdir="models")
    net=tf.keras.applications.InceptionV3(include_top=False,weights=str(weights),
                                           input_shape=(192,384,3))
    model=tf.keras.Model(net.input,[net.get_layer(k).output for k in ("mixed2","mixed7","mixed10")])
    model.trainable=False
    batches=[]
    for start in range(0,len(images),12):
        x=tf.convert_to_tensor(images[start:start+12,:,:,None],dtype=tf.float32)
        tensors=model(tf.repeat(x/127.5-1,3,axis=-1),training=False)
        blocks=[]
        for tensor in tensors:
            a=tensor.numpy()
            blocks.extend((unit(a.mean(axis=(1,2))),unit(a.std(axis=(1,2)))))
        np.testing.assert_allclose(blocks[2],raw[start:start+len(x)],atol=1e-6,rtol=0)
        batches.append(unit(np.concatenate(blocks,axis=1)))
        if start%120==0:
            print(start, [tuple(t.shape) for t in tensors],flush=True)
    texture=np.concatenate(batches)
    np.testing.assert_allclose(np.linalg.norm(texture,axis=1),1,atol=1e-6,rtol=0)
    dest.parent.mkdir(exist_ok=True,parents=True)
    with dest.open("xb") as fp:
        np.savez(fp,texture=texture,raw=raw,extractor=digest(Path(__file__)),weights=WEIGHTS)
    print("Completed",dest,texture.shape,sha256(texture.tobytes()).hexdigest())


if __name__=="__main__":
    embed(*map(Path,sys.argv[1:]))
