# SEM image comparison across acquisition days

**A single calibration day missed all 50 porous images from 1 July 2015.** I tested whether changing the image contrast and rotating the reference films could recover them without increasing false alarms overall. The prespecified combination lost more hits on other dates than it recovered. Two exploratory alternatives improved the counts. None met the 5% pooled false-alarm target.

| Method | July hits | Paired film errors | All porous hits | All film errors |
|---|---:|---:|---:|---:|
| SEM-02 global 5-NN, single calibration | 0/50 | 0/57 | 61/121 | 23/231 |
| Equalized, day-balanced ranks · primary | 22/50 | 0/57 | 50/121 | 18/231 |
| Original contrast, median rank | 22/50 | 1/57 | 80/121 | 19/231 |
| Percentile stretch, median rank | 26/50 | 1/57 | 74/121 | 17/231 |

![Porous hits and film errors for all 20 strategies](evidence/v3/comparison.png)

**Scope.** On [NFFA-EUROPE SEM v1.0](https://b2share.eudat.eu/records/qtq9v-ys023), I kept repeated fields together and held out whole dates. Of 472 unique images, 120 lacked readable dates. The 57 comparison films came from other days. No film day overlaps a porous day. Imaging conditions and category are confounded. These are image-category results with no defect labels or specimen IDs. Prior runs exposed all four porous dates.

**What still fails.** All 20 strategies missed the same 11 July images. The original-contrast median reduced pooled film errors but raised the equally weighted daily rate from 7.07% to 8.93%. It needs testing on independent days with both categories.

[SEM-03 results and failures](evidence/v3/REPORT.md) · [實驗紀錄](evidence/LOG.md) · [Diagnosis](evidence/v3/DIAGNOSIS.md) · [Papers](evidence/v3/PAPERS.md) · [Protocol](evidence/v3/PROTOCOL.md) · [Verification](evidence/v3/VERIFY.md)

## Reproduce SEM-03

Inside **codex-sem/**, audit the recorded predictions with Python 3.10+ and the standard library.

```sh
python3 evidence/v3/verify.py evidence/v3/results
python3 evidence/v3/verify_summary.py evidence/v3/results
```

For a full rebuild, use new output paths and Python 3.12. The two archives total about 317 MB. Keras downloads about 88 MB of ImageNet weights if absent. Use the committed date folds. If you already have the verified SEM-02 feature cache, you can start at the third-round feature step using its path.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evidence/requirements.txt
python evidence/fetch.py sem_run/sem_dataset
python evidence/v2/encode.py sem_run/sem_dataset sem_run/second/features.npz
python evidence/v3/features.py sem_run/second/features.npz sem_run/third/features.npz
python evidence/v3/compare.py sem_run/third/features.npz sem_run/third/replay
python evidence/v3/verify.py sem_run/third/replay
python evidence/v3/verify_summary.py sem_run/third/replay
python evidence/v3/check_features.py sem_run/third/features.npz sem_run/third/replay
python evidence/v3/figure.py sem_run/third/replay sem_run/third/comparison.png
diff -rq evidence/v3/results sem_run/third/replay
```

Two isolated environments on the same Mac produced identical feature files, nine result files and figures. Exact floating-point and font rendering may vary by platform. Keep local caches, images and environments out of Git.

<details>
<summary>SEM-02 · Date splits, autoencoder and baseline results, with earlier reproduction steps</summary>

Run the following historical workflow in a fresh folder or reuse existing downloads and skip duplicate setup steps.

**A strong image-level ranking did not translate into a reliable cutoff.** On 352 images from [NFFA-EUROPE SEM v1.0](https://b2share.eudat.eu/records/qtq9v-ys023), higher-resolution 5-NN scored .967 mean AUROC when dates could overlap across folds. Keeping entire days together reduced it to .856. It missed every porous image on one of four held-out porous days.

![Results by held-out day for eight scoring methods](evidence/v2/comparison.png)

I recovered the dates printed on 231 film and 121 porous images. I excluded 120 images without readable dates, removed the lower instrument strip and grouped repeated fields. All 14 film dates differed from the four porous dates. **The comparison cannot separate morphology from acquisition effects.** Labels describe categories, without defect ground truth or specimen identifiers.

## What the comparison shows

- With identical input detail, frozen global 5-NN ranked below the autoencoder on average (.796 vs .841). Higher resolution improved 5-NN, while maximum pooling of local distances hurt.
- At independently calibrated cutoffs, higher-resolution 5-NN flagged 61/121 porous images and 23/231 films. No method kept the observed film false-positive rate below 5%.
- SEM-01 had a repeated field in validation and test. [The original results](evidence/REPORT.md) are retained for audit. SEM-02 reuses images and is exploratory.

[Results and failures](evidence/v2/REPORT.md) · [實驗紀錄](evidence/LOG.md) · [Literature](evidence/v2/PAPERS.md) · [Audit](evidence/v2/AUDIT.md) · [Protocol](evidence/v2/PROTOCOL.md) · [Amendment](evidence/v2/AMENDMENT.md)

## Reproduce SEM-02

Run inside **codex-sem/**. The first three checks need only Python 3.10+ and the repository files.

```sh
python3 evidence/check.py evidence/results
python3 evidence/v2/verify.py evidence/v2/results
python3 evidence/v2/verify_outputs.py evidence/v2/results
```

To rebuild from public images, use Python 3.12 and new output paths. The download includes two archives (~317 MB). Keras fetches the ImageNet InceptionV3 backbone (~88 MB) if absent. Raw images, feature caches and weights stay out of Git.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evidence/requirements.txt
python evidence/fetch.py sem_run/sem_dataset
python evidence/v2/extract_dates.py sem_run/sem_dataset sem_run/dates.csv
cmp evidence/v2/dates.csv sem_run/dates.csv
python evidence/v2/encode.py sem_run/sem_dataset sem_run/features.npz
python evidence/v2/fit.py sem_run/features.npz sem_run/replay
python evidence/v2/score.py sem_run/features.npz sem_run/replay
python evidence/v2/verify.py sem_run/replay
python evidence/v2/verify_outputs.py sem_run/replay
python evidence/v2/figure.py sem_run/replay sem_run/comparison.png
diff -rq evidence/v2/results sem_run/replay
```

Two isolated environments on the same Apple Silicon Mac produced identical feature arrays, 13 output files and plots. Platform and font differences may affect exact replay. See [verification details](evidence/v2/VERIFY.md), [date transcription](evidence/v2/DATES.md) and the [SEM-01 reproduction steps](SEM-01.md).

</details>

Data and SEM-01 inset by Rossella Aversa, Mohammad Hadi Modarres, Stefano Cozzini and Regina Ciancio (2018), [NFFA-EUROPE SEM Dataset](https://b2share.eudat.eu/records/qtq9v-ys023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original figure uses a resized grayscale center crop.
