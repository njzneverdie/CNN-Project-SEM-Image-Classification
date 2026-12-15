"""Figures for the Claude improvement run, plus a replay check of M4 scores.

python figure.py <data_root> <sem01_results_dir> <out_dir_from_improve.py>
Rebuilds the M4 memory bank (deterministic), recomputes M4 scores for the two
failure images, checks them against scores.csv, and draws ROC curves + heatmaps.
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
import improve as I


def roc(s, y):
    order = np.argsort(-s); t = y[order]
    tpr = np.r_[0, np.cumsum(t) / t.sum()]; fpr = np.r_[0, np.cumsum(~t) / (~t).sum()]
    return fpr, tpr


def main(root, sem01, out):
    R = list(csv.DictReader(open(out / "scores.csv"))); M = json.load(open(out / "metrics.json"))
    y = np.array([r["label"] == "porous" for r in R])
    show = [("SEM01_baseline", "SEM-01 baseline (center crop)", "#999999", "--"),
            ("SEM01_ae", "SEM-01 AE (center crop)", "#3b6fb6", "--"),
            ("M1_full_baseline", "M1 baseline, full frame", "#555555", "-"),
            ("M2_full_ae_s42", "M2 AE, full frame, max", "#3b6fb6", "-"),
            ("M3_full_ssim_ae_s42", "M3 SSIM-AE, full frame", "#c77c2a", "-"),
            ("M4_patchcore", "M4 PatchCore-style (ImageNet ResNet50)", "#b0302a", "-")]
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for k, lab, c, ls in show:
        s = np.array([float(r[k]) for r in R]); f, t = roc(s, y)
        lo, hi = M[k]["ci95"]
        ax.plot(f, t, color=c, ls=ls, lw=1.8, label=f"{lab}: {M[k]['auc']:.3f} [{lo:.3f}, {hi:.3f}]")
        ax.plot(M[k]["fpr"], M[k]["recall"], "o", color=c, ms=6)
    ax.plot([0, 1], [0, 1], ":", color="k", lw=.8)
    ax.set_xlabel("film false-positive rate (61 held-out films)"); ax.set_ylabel("porous recall (169 porous)")
    ax.set_title("Image AUROC [95% bootstrap]; dots = validation-fixed cutoffs", fontsize=9)
    ax.legend(fontsize=7, loc="lower right"); fig.tight_layout(); fig.savefig(out / "roc.png", dpi=150)

    # rebuild M4 bank and compute heatmaps for both failure images
    man = list(csv.DictReader(open(sem01 / "manifest.csv")))
    train = [root / r["path"] for r in man if r["split"] == "train"]
    score_fn, info = I.m4(train, out)
    lock = json.load(open(out / "lock.json"))
    assert info["bank_sha256"] == lock["info"]["M4_patchcore"]["bank_sha256"], "memory bank differs"
    fail = json.load(open(out / "failure.json"))["case"]["path"]
    sem01_fail = json.load(open(sem01 / "failure.json"))["path"]
    thr = lock["thresholds"]["M4_patchcore"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
    replay = {}
    for row, p in enumerate([sem01_fail, fail]):
        hm, s = I.m4_heatmap(score_fn, root / p)
        hm = np.asarray(Image.fromarray(hm.astype(np.float32)).resize((1024, 676), Image.Resampling.BILINEAR))
        ref = float(next(r for r in R if r["path"] == p)["M4_patchcore"])
        replay[p] = dict(replayed=s, scores_csv=ref)
        g = np.asarray(Image.open(root / p).convert("L"))
        axs[row, 0].imshow(g, cmap="gray"); axs[row, 0].axhline(round(g.shape[0] * I.KEEP_FRAC), color="y", lw=1)
        axs[row, 0].set_title(("SEM-01 failure: " if row == 0 else "M4 failure: ") + Path(p).name[:14] + "…", fontsize=9)
        im = axs[row, 1].imshow(hm, cmap="inferno", vmin=0, vmax=max(thr * 1.3, hm.max()))
        axs[row, 1].contour(hm > thr, levels=[0.5], colors="c", linewidths=0.8)
        axs[row, 1].set_title(f"M4 patch distance, image score {s:.1f} vs cutoff {thr:.1f}", fontsize=9)
        fig.colorbar(im, ax=axs[row, 1], fraction=0.03)
        for a in axs[row]: a.axis("off")
    fig.suptitle("Yellow line: rows below are dropped (instrument bar). Cyan: patches above the cutoff.", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "failure_cases.png", dpi=130)
    json.dump(replay, open(out / "replay_check.json", "w"), indent=1)
    print(replay)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
