"""Build a resumable per-original texture pyramid without fitting on SEM images."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import sys
import time
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"v2"))
from encode import np, tf, unit, digest, WEIGHTS

def model():
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    name="inception_v3_weights_tf_dim_ordering_tf_kernels_notop.h5"
    path=tf.keras.utils.get_file(name,
        "https://storage.googleapis.com/tensorflow/keras-applications/inception_v3/"+name,
        file_hash=WEIGHTS,hash_algorithm="sha256",cache_subdir="models")
    net=tf.keras.applications.InceptionV3(include_top=False,weights=str(path),
                                         input_shape=(192,384,3))
    tower=tf.keras.Model(net.input,[net.get_layer(k).output for k in ("mixed2","mixed7","mixed10")])
    tower.trainable=False
    return tower

def embed(tower,batch):
    x=tf.convert_to_tensor(np.stack(batch)[:,:,:,None],dtype=tf.float32)
    blocks=[]
    for layer in tower(tf.repeat(x/127.5-1,3,axis=-1),training=False):
        a=layer.numpy()
        blocks.extend((unit(a.mean(axis=(1,2))),unit(a.std(axis=(1,2)))))
    return unit(np.concatenate(blocks,axis=1))

def build(root,base,out):
    start=time.monotonic()
    old=json.loads((ROOT/"v4/results/design.json").read_text())
    for path in ("results/manifest.csv","v2/results/splits.csv"):
        if digest(ROOT/path)!=old["inputs"][path]:
            raise ValueError(path)
    manifest=list(csv.DictReader((ROOT/"results/manifest.csv").read_text().splitlines()))
    dated={r["path"] for r in csv.DictReader((ROOT/"v2/results/splits.csv").read_text().splitlines())
           if r["scheme"]=="date"}
    ids=np.array([i for i,r in enumerate(manifest) if r["path"] in dated])
    with np.load(base,allow_pickle=False) as fp:
        original=fp["texture"]
    if len(ids)!=352 or sha256(original.tobytes()).hexdigest()!=old["features"]["texture"]:
        raise ValueError("Verify SEM-04 inventory and feature hash")
    out.mkdir(parents=True,exist_ok=True)
    meta={"script":digest(Path(__file__)),"manifest":old["inputs"]["results/manifest.csv"],
          "weights":WEIGHTS,"parent":old["features"]["texture"],"indices":ids.tolist()}
    info=out/"metadata.json"
    if info.exists():
        if json.loads(info.read_text())!=meta:
            raise ValueError("Different zoom run in this folder")
    else:
        if any(out.iterdir()):
            raise ValueError("Use an empty directory")
        info.write_text(json.dumps(meta,indent=2)+"\n")
    if (out/"features.npz").exists():
        raise FileExistsError(out/"features.npz")
    tower=model()
    levels=[original[ids].astype(float)]
    for n in (2,4):
        chunks=[]
        for first in range(0,len(ids),12):
            group=ids[first:first+12]
            file=out/f"level{n}-{first:03}.npz"
            if file.exists():
                with np.load(file,allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["ids"],group)
                    vectors=saved["tiles"]
                    if str(saved["sha"])!=sha256(vectors.tobytes()).hexdigest():
                        raise ValueError(file)
            else:
                rows=[]
                tiles=[]
                for i in group:
                    r=manifest[i]
                    path=root/r["path"]
                    if digest(path)!=r["sha256"]:
                        raise ValueError(path)
                    with Image.open(path) as im:
                        image=im.convert("L").crop((0,32,1023,544)).resize(
                            (1024,512),Image.Resampling.LANCZOS)
                    w,h=1024//n,512//n
                    for y in range(0,512,h):
                        for x in range(0,1024,w):
                            tile=image.crop((x,y,x+w,y+h)).resize((384,192),Image.Resampling.LANCZOS)
                            tiles.append(np.asarray(tile))
                            if len(tiles)==12:
                                rows.append(embed(tower,tiles))
                                tiles=[]
                if tiles:
                    rows.append(embed(tower,tiles))
                vectors=np.concatenate(rows).reshape(len(group),n*n,-1)
                temp=file.with_suffix(".tmp")
                with temp.open("wb") as stream:
                    np.savez(stream,ids=group,tiles=vectors,sha=sha256(vectors.tobytes()).hexdigest())
                temp.replace(file)
            if vectors.shape!=(len(group),n*n,6208):
                raise ValueError(file)
            np.testing.assert_allclose(np.linalg.norm(vectors,axis=2),1,rtol=0,atol=1e-6)
            chunks.append(unit(vectors.astype(float).mean(axis=1)))
            print("grid",n,"complete",first+len(group),"of",len(ids),"elapsed",round(time.monotonic()-start),flush=True)
        levels.append(np.concatenate(chunks))
    pooled=unit(np.mean(levels,axis=0))
    with (out/"features.npz").open("xb") as stream:
        np.savez(stream,ids=ids,level2=levels[1],level4=levels[2],pyramid=pooled,source=meta["script"])
    print("Pyramid",sha256(pooled.tobytes()).hexdigest(),flush=True)

if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
