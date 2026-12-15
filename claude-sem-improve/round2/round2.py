"""Round 2 (see round2/PROTOCOL.md). Run from claude-sem-improve/:

KEEP_FRAC=0.78 python round2/round2.py <data_root> sem01_inputs results_s1 <out_dir>
"""
import csv, hashlib, json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
assert abs(float(os.environ.get("KEEP_FRAC", "0")) - 0.78) < 1e-9, "set KEEP_FRAC=0.78 (S1 input)"
import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
import improve as I

SEED, K = 42, 5
LBP = [(8, 1), (16, 2), (24, 3)]
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def sha(b): return hashlib.sha256(b).hexdigest()


def texture(path):
    g = np.asarray(I.frame(path).resize((448, I.H_PC), Image.Resampling.LANCZOS), np.uint8)
    f = []
    for p, r in LBP:
        code = local_binary_pattern(g, p, r, method="uniform")
        h, _ = np.histogram(code, bins=np.arange(p + 3))
        f.extend(h / h.sum())
    q = (g // 8).astype(np.uint8)                       # 32 gray levels
    m = graycomatrix(q, [1, 2, 4], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32,
                     symmetric=True, normed=True)
    for prop in GLCM_PROPS:
        f.extend(graycoprops(m, prop).mean(1))          # average over angles, per distance
    f.extend([g.mean() / 255, g.std() / 255])
    return np.array(f, np.float64)


def col(rows, k): return np.array([float(r[k]) for r in rows])


def main(root, sem01, s1, out):
    out.mkdir(parents=True, exist_ok=False)
    man = list(csv.DictReader(open(sem01 / "manifest.csv")))
    for r in man:
        if sha((root / r["path"]).read_bytes()) != r["sha256"]:
            raise ValueError("changed file " + r["path"])
    S = {k: [r for r in man if r["split"] == k] for k in ("train", "val", "test")}
    F = {k: np.stack([texture(root / r["path"]) for r in v]) for k, v in S.items()}
    assert F["train"].shape[1] == 74
    c, s = F["train"].mean(0), F["train"].std(0).clip(min=1e-8)
    Z = {k: (v - c) / s for k, v in F.items()}

    def r1(z):
        d = np.linalg.norm(z[:, None] - Z["train"][None], axis=2)
        return np.sort(d, 1)[:, :K].mean(1)

    V = list(csv.DictReader(open(s1 / "validation.csv"))); T = list(csv.DictReader(open(s1 / "scores.csv")))
    assert [r["path"] for r in V] == [r["path"] for r in S["val"]]
    assert [r["path"] for r in T] == [r["path"] for r in S["test"]]
    val = {"R1_texture_knn": r1(Z["val"]), "M1_S1": col(V, "M1_full_baseline"), "M4_S1": col(V, "M4_patchcore")}
    zs = {k: (val[k].mean(), val[k].std()) for k in val}
    zf = lambda k, x: (x - zs[k][0]) / zs[k][1]
    val["R2_fuse_M1_M4"] = zf("M1_S1", val["M1_S1"]) + zf("M4_S1", val["M4_S1"])
    val["R3_fuse_M1_M4_R1"] = val["R2_fuse_M1_M4"] + zf("R1_texture_knn", val["R1_texture_knn"])
    thr = {k: float(np.quantile(v, 0.95, method="higher")) for k, v in val.items()}
    json.dump(dict(thresholds=thr, zscore_from_val={k: list(map(float, v)) for k, v in zs.items()},
                   feature_center=c.tolist(), feature_scale=s.tolist(), k=K,
                   protocol_sha256=sha((Path(__file__).parent / "PROTOCOL.md").read_bytes()),
                   code_sha256=sha(Path(__file__).read_bytes())), open(out / "lock.json", "x"), indent=1)
    print("LOCKED", thr, flush=True)

    test = {"R1_texture_knn": r1(Z["test"]), "M1_S1": col(T, "M1_full_baseline"), "M4_S1": col(T, "M4_patchcore")}
    test["R2_fuse_M1_M4"] = zf("M1_S1", test["M1_S1"]) + zf("M4_S1", test["M4_S1"])
    test["R3_fuse_M1_M4_R1"] = test["R2_fuse_M1_M4"] + zf("R1_texture_knn", test["R1_texture_knn"])
    y = np.array([r["label"] == "porous" for r in S["test"]])
    res = I.summarize(y, test, thr, ["M1_S1", "M4_S1"])
    json.dump(res, open(out / "metrics.json", "x"), indent=1)
    with open(out / "scores.csv", "x", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", *test])
        for i, r in enumerate(S["test"]): w.writerow([r["path"], r["label"], *[float(v[i]) for v in test.values()]])
    with open(out / "validation.csv", "x", newline="") as f:
        w = csv.writer(f); w.writerow(["path", *val])
        for i, r in enumerate(S["val"]): w.writerow([r["path"], *[float(v[i]) for v in val.values()]])
    for k in test:
        r = res[k]
        diffs = " ".join(f"{a}: {b['auc']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]"
                         for a, b in r.items() if a.startswith("minus"))
        print(f"{k:18s} AUROC {r['auc']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] "
              f"TP {r['tp']} FN {r['fn']} FP {r['fp']} TN {r['tn']}  {diffs}")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:5]))
