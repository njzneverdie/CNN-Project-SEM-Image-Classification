"""External check E (see round2/EXTERNAL_CHECK.md). Run from claude-sem-improve/:

KEEP_FRAC=0.78 python round2/external_check.py <films_porous_root> <ext_root> <ext_list.txt> <out_dir>
Everything is locked from results_s1/ and round2/results/; nothing is refit or re-thresholded.
"""
import csv, hashlib, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np
from PIL import Image
import improve as I
import round2 as R

N_PER = {"Fibres": None, "Powder": 300, "Particles": 300}


def sha(b): return hashlib.sha256(b).hexdigest()


def pix(path):
    g = Image.open(path).convert("L"); return sha(str(g.size).encode() + g.tobytes())


def bar_top(path):
    g = np.asarray(Image.open(path).convert("L")); h = g.shape[0]
    white = (g > 235).mean(1)
    c = [y for y in range(int(h * 0.6), h) if white[y] > 0.5]
    return (min(c) if c else None), h


def main(root, ext_root, ext_list, out):
    out.mkdir(parents=True, exist_ok=False)
    base = HERE.parent
    man = list(csv.DictReader(open(base / "sem01_inputs/manifest.csv")))
    films_pix = {r["pixel_sha256"] for r in man if r["label"] == "films"}
    seen, chosen, log = set(films_pix), [], {}
    for p in [l.strip() for l in open(ext_list) if l.strip()]:
        cat = p.split("/")[0]
        lg = log.setdefault(cat, dict(listed=0, duplicate=0, bar_inside_input=0, kept=0))
        lg["listed"] += 1
        if N_PER[cat] is not None and lg["kept"] >= N_PER[cat]:
            continue
        ph = pix(ext_root / p)
        if ph in seen:
            lg["duplicate"] += 1; continue
        top, h = bar_top(ext_root / p)
        if top is not None and top < round(h * I.KEEP_FRAC):
            lg["bar_inside_input"] += 1; continue
        seen.add(ph); chosen.append((cat, p)); lg["kept"] += 1
    print(log, flush=True)

    # locked artefacts
    s1_lock = json.load(open(base / "results_s1/lock.json"))
    r2_lock = json.load(open(HERE / "results/lock.json"))
    r2_test = list(csv.DictReader(open(HERE / "results/scores.csv")))
    S = {k: [r for r in man if r["split"] == k] for k in ("train", "test")}
    test_films = [r for r in S["test"] if r["label"] == "films"]

    Xtr = np.stack([I.small(I.frame(root / r["path"])) for r in S["train"]])
    m1 = I.m1(Xtr, None)
    pc, info = I.m4([root / r["path"] for r in S["train"]], out)
    assert info["bank_sha256"] == s1_lock["info"]["M4_patchcore"]["bank_sha256"], "M4 bank differs from S1"
    Ftr = np.stack([R.texture(root / r["path"]) for r in S["train"]])
    c, s = Ftr.mean(0), Ftr.std(0).clip(min=1e-8)
    assert np.allclose(c, r2_lock["feature_center"]) and np.allclose(s, r2_lock["feature_scale"])
    Ztr = (Ftr - c) / s
    r1 = lambda F: np.sort(np.linalg.norm(((F - c) / s)[:, None] - Ztr[None], axis=2), 1)[:, :R.K].mean(1)

    def score(paths, small_imgs):
        sc = {"M1_S1": m1(small_imgs), "M4_S1": pc(paths), "R1_texture_knn": r1(np.stack([R.texture(p) for p in paths]))}
        z = r2_lock["zscore_from_val"]; zf = lambda k: (sc[k] - z[k][0]) / z[k][1]
        sc["R2_fuse_M1_M4"] = zf("M1_S1") + zf("M4_S1")
        sc["R3_fuse_M1_M4_R1"] = sc["R2_fuse_M1_M4"] + zf("R1_texture_knn")
        return sc

    fp = [root / r["path"] for r in test_films]
    neg = score(fp, np.stack([I.small(I.frame(p)) for p in fp]))
    ref = {r["path"]: r for r in r2_test}
    for k in neg:                                       # replay check vs round 2 test films
        old = np.array([float(ref[r["path"]][k]) for r in test_films])
        assert np.allclose(neg[k], old, rtol=1e-5, atol=1e-6), f"replay mismatch {k}"
    ep = [ext_root / p for _, p in chosen]
    pos = score(ep, np.stack([I.small(I.frame(p)) for p in ep]))
    cats = np.array([c for c, _ in chosen])

    thr = r2_lock["thresholds"]
    res = {}
    for name, mask in [("pooled", np.ones(len(cats), bool))] + [(c, cats == c) for c in N_PER]:
        sc = {k: np.r_[neg[k], pos[k][mask]] for k in neg}
        y = np.r_[np.zeros(len(test_films), bool), np.ones(mask.sum(), bool)]
        res[name] = I.summarize(y, sc, thr, ["M1_S1"])
        res[name]["n_pos"] = int(mask.sum())
    json.dump(dict(selection=log, results=res), open(out / "metrics.json", "x"), indent=1)
    with open(out / "scores.csv", "x", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "category", *pos])
        for i, (cat, p) in enumerate(chosen): w.writerow([p, cat, *[float(v[i]) for v in pos.values()]])
    for name, r in res.items():
        print(f"== {name} (n_pos={r['n_pos']})")
        for k in neg:
            m = r[k]; d = m.get("minus_M1_S1")
            ds = f" minus M1 {d['auc']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else ""
            print(f"  {k:18s} AUROC {m['auc']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] recall {m['recall']:.2f}{ds}")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:5]))
