# SEM imaging across acquisition days

**Can we flag at least 40 of 71 porous images with at most six false alarms among 136 film images?** None of the twelve SEM-06 comparisons met both limits. A centered texture control improved recall from 26/71 to 31/71 with the same three film errors (2.21%). On the worst day it flagged 1/17 films (5.88%).

![Twelve methods under a six-error limit](evidence/v6/comparison.png)

I compared two [NFFA-EUROPE SEM](https://b2share.eudat.eu/records/qtq9v-ys023) image categories using 2013–14 reference and calibration dates. I removed the instrument strip, extracted frozen InceptionV3 features and kept every crop with its parent. All 207 later images had appeared in earlier experiments. These results describe image categories on those dates. There are no defect annotations or verified specimen identifiers. No date contains both classes.

**Failure case.** My prespecified method required support from four of 16 tiles. It found eight of 11 historical misses, yet lost 21 baseline hits and added only 14. The net result was 19 hits and two false alarms, both on the same day. Every method missed porous image 315. The [seven-condition stress test](evidence/v5/STRESS_TABLES.md) also showed how blur erased all five hard cases previously recovered by the pyramid rule.

[中文報告與失敗案例](evidence/v6/REPORT.md) · [All comparisons](evidence/v6/TABLES.md) · [Literature](evidence/v6/PAPERS.md) · [Protocol](evidence/v6/PROTOCOL.md) · [Training comparison](evidence/v6/TAIL_PLAN.md) · [實驗紀錄](evidence/LOG.md)

## Verify the published results

Use Python 3.10+ from **codex-sem/**. These commands use the standard library and require no downloads. The [SEM-06 replay guide](evidence/v6/REPLAY.md) and [SEM-05 guide](evidence/v5/REPLAY.md) cover the full rebuild from public images, environments and verification limits.

```sh
python3 -B -I -S evidence/v5/audit_stress.py evidence/v5/stability --self-test
python3 -B -I -S evidence/v6/verify.py evidence/v6/results --self-test
python3 -B -I -S evidence/v6/verify.py evidence/v6/tail --tail --self-test
```

<details>
<summary>SEM-05 · Scale, chronological updates and acquisition stress tests</summary>

**Can a method trained on earlier imaging conditions flag at least 40 of 71 porous images while misclassifying fewer than 5% of 136 films?** Neither of my two prespecified SEM-05 methods did. Using only 2013–14 references, a local darkness score found 44 images but flagged 23 films. A multiscale texture rule made just three film errors but found only 18 porous images.

![Calendar comparison and daily error counts](evidence/v5/comparison.png)

I compared two [NFFA-EUROPE SEM](https://b2share.eudat.eu/records/qtq9v-ys023) image categories, removing the instrument strip and holding out entire acquisition dates. A frozen InceptionV3 encoder supplied texture features. Each crop stayed with its original image. These images have category labels but lack verified specimen identifiers and defect annotations. Every date contains only one class. The same data had been examined during earlier experiments.

**What went wrong?** The earlier rank assigned the same extreme score to 68 porous images and 43 films. Continuous scores separated some of them. Even with hindsight, no single threshold on the 27 fixed calendar comparisons reached 40 hits at six or fewer film errors. Simulating complete labels after each previous imaging day recovered 35/71 at 4/136 errors with the original texture anchor rule. That scenario requires timely labels. It cannot help the first day's 11 difficult cases.

[Report](evidence/v5/REPORT.md) · [11 cases](evidence/v5/CASES.md) · [Calendar and paired results](evidence/v5/results/summary.csv) · [Reference-day sensitivity](evidence/v5/DAY_EFFECTS.md) · [Literature](evidence/v5/PAPERS.md) · [中文實驗紀錄](evidence/LOG.md)

## Reproduce SEM-05

From **codex-sem/**, audit the archived main comparison with Python 3.10+ and no downloads.

```sh
python3 -B evidence/v5/verify.py evidence/v5/results --self-test
```

To regenerate the main comparisons from JPEGs in a fresh directory, see the [replay guide](evidence/v5/REPLAY.md). The full acquisition stress test runs separately from the primary comparison.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evidence/requirements.txt
python -B evidence/fetch.py sem_run/images
python -B evidence/v5/replay.py sem_run/images sem_run/rebuild
```

</details>

<details>
<summary>SEM-04 · Why low error on historical folds failed in time order</summary>

**A distance ratio recovered 9 of 11 persistent misses. Its false-alarm rate rose from 1.73% to 38.97% when only earlier reference images were available.** I compared two image categories in [NFFA-EUROPE SEM v1.0](https://b2share.eudat.eu/records/qtq9v-ys023), testing what changes when images come from dates absent from the reference library.

![SEM-04 comparison of historical folds, calendar transfer and all 11 earlier misses](evidence/v4/comparison.png)

## What I measured

I removed the instrument strip, held out complete acquisition dates and used the same 352 dated images across 42 scoring and calibration combinations. The original single-class control found 80/121 porous images and flagged 19/231 films. My two prespecified candidates failed to meet all criteria.

An exploratory method compares the fifth-nearest film and porous references in a frozen multiscale texture representation. It requires **labels from both classes**. It found 82/121 porous images with 4/231 film errors in the original pairing. It gained 22 hits and lost 20. All four errors came from the same day. Three appear to show an overlapping field at different magnifications.

## Where it breaks

Fitting before 2015 and testing from 2015 onward yielded 70/71 hits and 53/136 film errors. Requiring a local texture check reduced errors to 4/136 but retained only 19/71 hits. No tested calendar rule kept false alarms below 5% while matching the control’s 40 hits. The film and porous categories share no acquisition dates. There are no defect labels or verified specimen identifiers.

[Results and failure cases](evidence/v4/REPORT.md) · [中文實驗紀錄](evidence/LOG.md) · [All 42 comparisons](evidence/v4/TABLES.md) · [Paper notes](evidence/v4/PAPERS.md) · [Protocol](evidence/v4/PROTOCOL.md) · [Reproduction guide](evidence/v4/REPLAY.md)

## Reproduce SEM-04

From **codex-sem/**, audit the recorded results offline with Python 3.10+.

```sh
python3 -B evidence/v4/verify.py evidence/v4/results --self-test
```

For the complete run from public images, start with a fresh output path. The downloads include about 317 MB of image archives and 88 MB of model weights if absent.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evidence/requirements.txt
python evidence/fetch.py sem_run/sem_dataset
python -B evidence/v4/replay.py sem_run/sem_dataset sem_run/fourth
```

The release checks exact feature hashes on the reference platform. [Environment notes](evidence/v4/REPLAY.md) and [independent verification](evidence/v4/VERIFY.md) describe portability limits. Keep raw data, caches and environments out of Git.

</details>

<details>
<summary>Earlier rounds · SEM-03 calibration, SEM-02 date folds and SEM-01 autoencoder</summary>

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

</details>

Data and SEM-01 inset by Rossella Aversa, Mohammad Hadi Modarres, Stefano Cozzini and Regina Ciancio (2018), [NFFA-EUROPE SEM Dataset](https://b2share.eudat.eu/records/qtq9v-ys023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original figure uses a resized grayscale center crop.
