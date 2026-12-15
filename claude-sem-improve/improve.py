"""Claude's paper-based improvements to SEM-01. See PROTOCOL.md (fixed before test scoring).

python improve.py <data_root> <sem01_results_dir> <out_dir>
  data_root          contains Films_Coated_Surface/ and Porous_Sponge/ (NFFA-EUROPE SEM v1.0)
  sem01_results_dir  ChatGPT's evidence/results (read-only: manifest.csv, scores.csv)
"""
import csv, hashlib, json, os, sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
from PIL import Image
import tensorflow as tf

SEED = 42
# Primary run (PROTOCOL.md): keep top 676/768 rows. Sensitivity run S1 (post hoc, see
# REPORT.md): keep top 0.78 of rows, which removes the instrument bar in every image.
KEEP_FRAC = float(os.environ.get("KEEP_FRAC", 676 / 768))
H_SMALL = round(224 * KEEP_FRAC * 768 / 1024)          # 148 for the primary run
YS = sorted({0, (H_SMALL - 64) // 2, H_SMALL - 64})     # [0, 42, 84] for the primary run
XS = list(range(0, 161, 32))
NT = len(XS) * len(YS)
H_PC = round(448 * KEEP_FRAC * 768 / 1024)              # 296 for the primary run
BANK = 10_000


def sha(b): return hashlib.sha256(b).hexdigest()


def read_csv(p): return list(csv.DictReader(open(p)))


def frame(path):
    g = Image.open(path).convert("L")
    w, h = g.size
    return g.crop((0, 0, w, round(h * KEEP_FRAC)))


def small(g): return np.asarray(g.resize((224, H_SMALL), Image.Resampling.LANCZOS), np.float32) / 255


def tiles(x):  # x: (N,148,224) -> (N*18,64,64,1)
    return np.stack([x[:, y:y + 64, xx:xx + 64] for y in YS for xx in XS], 1).reshape(-1, 64, 64, 1)


# ---------------------------------------------------------------- M1 baseline
def m1(train, imgs):
    f = lambda t: np.column_stack([t.mean((1, 2, 3)), t.std((1, 2, 3))]).astype(np.float64)
    ft = f(tiles(train)); c, s = ft.mean(0), ft.std(0).clip(min=1e-8)
    return lambda x: (((f(tiles(x)) - c) / s) ** 2).sum(1).reshape(-1, NT).max(1)


# ---------------------------------------------------------------- M2 / M3 autoencoders
def ae_model():
    L = tf.keras.layers
    i = x = L.Input((64, 64, 1))
    for c in (32, 64, 128):
        x = L.Conv2D(c, 3, padding="same", activation="relu")(x); x = L.MaxPool2D(2)(x)
    for c in (128, 64, 32):
        x = L.Conv2DTranspose(c, 3, strides=2, padding="same", activation="relu")(x)
    return tf.keras.Model(i, L.Conv2D(1, 3, padding="same", activation="sigmoid")(x))


def tile_err(model, t, kind):
    out = []
    for s in range(0, len(t), 64):
        b = t[s:s + 64]; r = model(b, training=False)
        e = (1 - tf.image.ssim(b, r, 1.0, filter_size=11)).numpy() if kind == "ssim" \
            else np.square(b - r.numpy()).mean((1, 2, 3))
        out.extend(np.asarray(e, np.float64))
    return np.array(out)


def fit_ae(train, val, kind, seed):
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    model = ae_model()
    if kind == "ssim":
        loss = lambda y, p: 1 - tf.image.ssim(y, p, 1.0, filter_size=11)
    else:
        loss = "mse"
    model.compile(tf.keras.optimizers.Adam(1e-3), loss)
    x, v = tiles(train), tiles(val)
    rng = np.random.default_rng(seed); best, hist = np.inf, []
    for ep in range(1, 16):
        o = rng.permutation(len(x))
        for s in range(0, len(x), 32):
            b = x[o[s:s + 32]]; tl = float(model.train_on_batch(b, b))
        vm = float(tile_err(model, v, kind).mean()); hist.append(dict(epoch=ep, train=tl, val=vm))
        print(kind, seed, hist[-1], flush=True)
        if vm < best: best, w, sel = vm, model.get_weights(), ep
    model.set_weights(w)
    return (lambda imgs: tile_err(model, tiles(imgs), kind).reshape(-1, NT).max(1)), dict(epoch=sel, history=hist)


# ---------------------------------------------------------------- M4 PatchCore-style
def m4(train_paths, out):
    base = tf.keras.applications.ResNet50(include_top=False, weights="imagenet", input_shape=(H_PC, 448, 3))
    feat = tf.keras.Model(base.input, [base.get_layer("conv3_block4_out").output,
                                       base.get_layer("conv4_block6_out").output])

    def emb(paths):
        res = []
        for p in paths:
            g = np.asarray(frame(p).resize((448, H_PC), Image.Resampling.LANCZOS), np.float32)
            x = tf.keras.applications.resnet50.preprocess_input(np.repeat(g[None, ..., None], 3, -1))
            a, b = feat(x, training=False)
            a = tf.nn.avg_pool2d(a, 3, 1, "SAME")
            b = tf.image.resize(tf.nn.avg_pool2d(b, 3, 1, "SAME"), a.shape[1:3], "bilinear")
            res.append(tf.concat([a, b], -1).numpy().reshape(-1, a.shape[-1] + b.shape[-1]).astype(np.float32))
        return res

    tr = np.concatenate(emb(train_paths))
    print("memory candidates", tr.shape, flush=True)
    rng = np.random.default_rng(SEED)
    proj = tr @ (rng.normal(size=(tr.shape[1], 128)).astype(np.float32) / np.sqrt(128))
    sel = [int(rng.integers(len(proj)))]
    d = np.linalg.norm(proj - proj[sel[0]], axis=1)
    for _ in range(BANK - 1):                      # greedy k-center coreset (Roth et al. 2022)
        i = int(d.argmax()); sel.append(i)
        d = np.minimum(d, np.linalg.norm(proj - proj[i], axis=1))
    bank = tr[sel]; del tr, proj
    bb = (bank ** 2).sum(1)

    def score(paths):
        out = []
        for e in emb(paths):
            d2 = (e ** 2).sum(1)[:, None] - 2 * e @ bank.T + bb[None]
            out.append(float(np.sqrt(np.clip(d2.min(1), 0, None)).max()))
        return np.array(out)
    score.emb, score.bank = emb, bank          # used by figure.py only
    return score, dict(bank=len(bank), bank_sha256=sha(bank.tobytes()))


def m4_heatmap(score, path):
    """Patch NN-distance map (37x56) for one image, and its image score (max)."""
    e = score.emb([path])[0]; bank = score.bank
    d2 = (e ** 2).sum(1)[:, None] - 2 * e @ bank.T + (bank ** 2).sum(1)[None]
    d = np.sqrt(np.clip(d2.min(1), 0, None)).reshape(-1, 56)
    return d, float(d.max())


# ---------------------------------------------------------------- evaluation (same as SEM-01)
def pairs(s, y):
    g = s[y, None] - s[~y]
    return (g > 0) + 0.5 * (g == 0)


def summarize(y, scores, thr, refs):
    P = {k: pairs(v, y) for k, v in scores.items()}
    res = {}
    for k, v in scores.items():
        r = dict(auc=float(P[k].mean()))
        if k in thr:
            f = v > thr[k]
            r.update(threshold=thr[k], tp=int(f[y].sum()), fn=int((~f[y]).sum()),
                     fp=int(f[~y].sum()), tn=int((~f[~y]).sum()),
                     recall=float(f[y].mean()), fpr=float(f[~y].mean()))
        res[k] = r
    rng = np.random.default_rng(SEED); n, m = P[refs[0]].shape
    draws = {k: [] for k in P}
    for _ in range(2000):
        idx = np.ix_(rng.integers(n, size=n), rng.integers(m, size=m))
        for k in P: draws[k].append(P[k][idx].mean())
    D = {k: np.array(v) for k, v in draws.items()}
    for k in P:
        res[k]["ci95"] = np.quantile(D[k], [.025, .975]).tolist()
        for ref in refs:
            if k != ref:
                res[k][f"minus_{ref}"] = dict(auc=res[k]["auc"] - res[ref]["auc"],
                                              ci95=np.quantile(D[k] - D[ref], [.025, .975]).tolist())
    return res


def main(root, sem01, out):
    out.mkdir(parents=True, exist_ok=False)
    man = read_csv(sem01 / "manifest.csv")
    for r in man:                                  # data integrity vs SEM-01
        if sha((root / r["path"]).read_bytes()) != r["sha256"]:
            raise ValueError("changed file " + r["path"])
    S = {k: [r for r in man if r["split"] == k] for k in ("train", "val", "test")}
    P = {k: [root / r["path"] for r in v] for k, v in S.items()}
    X = {k: np.stack([small(frame(p)) for p in v]) for k, v in P.items()}
    ref = {r["path"]: r for r in read_csv(sem01 / "scores.csv")}
    test = S["test"]; y = np.array([r["label"] == "porous" for r in test])

    fns, info = {"M1_full_baseline": m1(X["train"], None)}, {}
    for kind, name in (("mse", "M2_full_ae"), ("ssim", "M3_full_ssim_ae")):
        for seed in (42, 43, 44):
            fn, inf = fit_ae(X["train"], X["val"], kind, seed)
            fns[f"{name}_s{seed}"], info[f"{name}_s{seed}"] = fn, inf
    pc, info["M4_patchcore"] = m4(P["train"], out)
    fns["M4_patchcore"] = None

    val, thr = {}, {}
    for k, fn in fns.items():
        val[k] = pc(P["val"]) if k == "M4_patchcore" else fn(X["val"])
        thr[k] = float(np.quantile(val[k], 0.95, method="higher"))
    json.dump(dict(thresholds=thr, info=info, protocol_sha256=sha(Path(__file__).with_name("PROTOCOL.md").read_bytes()),
                   code_sha256=sha(Path(__file__).read_bytes())), open(out / "lock.json", "x"), indent=1)
    print("LOCKED", thr, flush=True)

    scores = {k: (pc(P["test"]) if k == "M4_patchcore" else fn(X["test"])) for k, fn in fns.items()}
    scores["SEM01_baseline"] = np.array([float(ref[r["path"]]["baseline"]) for r in test])
    scores["SEM01_ae"] = np.array([float(ref[r["path"]]["ae"]) for r in test])
    with open(out / "scores.csv", "x", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", *scores])
        for i, r in enumerate(test): w.writerow([r["path"], r["label"], *[float(v[i]) for v in scores.values()]])
    with open(out / "validation.csv", "x", newline="") as f:
        w = csv.writer(f); w.writerow(["path", *val])
        for i, r in enumerate(S["val"]): w.writerow([r["path"], *[float(v[i]) for v in val.values()]])
    sem01_thr = json.load(open(sem01 / "lock.json"))["thresholds"]
    thr_all = dict(thr, SEM01_baseline=sem01_thr["baseline"], SEM01_ae=sem01_thr["ae"])
    res = summarize(y, scores, thr_all, ["SEM01_baseline", "SEM01_ae"])
    json.dump(res, open(out / "metrics.json", "x"), indent=1)
    primary = ["M1_full_baseline", "M2_full_ae_s42", "M3_full_ssim_ae_s42", "M4_patchcore"]
    best = max(primary, key=lambda k: res[k]["auc"])
    rows = [dict(path=r["path"], label=r["label"], s=float(scores[best][i])) for i, r in enumerate(test)]
    miss = [r for r in rows if r["label"] == "porous" and r["s"] <= thr[best]]
    fp = [r for r in rows if r["label"] == "films" and r["s"] > thr[best]]
    fail = min(miss, key=lambda r: (r["s"], r["path"])) if miss else \
        min(fp, key=lambda r: (-r["s"], r["path"]), default=None)
    json.dump(dict(method=best, threshold=thr[best], case=fail), open(out / "failure.json", "x"), indent=1)
    for k in scores:
        r = res[k]; extra = "" if "tp" not in r else f" TP {r['tp']} FN {r['fn']} FP {r['fp']} TN {r['tn']}"
        print(f"{k:24s} AUROC {r['auc']:.3f} {np.round(r['ci95'],3)}{extra}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
