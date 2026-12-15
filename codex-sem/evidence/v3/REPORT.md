# SEM-03 · Can a new calibration recover a missed acquisition day?

**The prespecified candidate failed.** Histogram equalization with day-balanced ranks recovered 22 of 50 porous images from 1 July 2015, but lost 33 hits on other days. An exploratory alternative, global 5-NN with the median of three ranks, recovered 22 while losing only three elsewhere. It raised total hits from 61 to 80 and reduced film false alarms from 23 to 19. **None of the 20 strategies met the 5% pooled false-alarm target.**

[Design fixed before scoring](PROTOCOL.md) · [Failure diagnosis](DIAGNOSIS.md) · [Research notes](PAPERS.md) · [中文紀錄](../LOG.md) · [Verification](VERIFY.md) · [Reproduce](../../README.md)

![All 20 combinations, showing porous hits and film false alarms in the July fold and across all folds](comparison.png)

## Why moving one cutoff was insufficient

The [SEM-02 control](../v2/REPORT.md) measured distance to the fifth closest reference film. Its 56 calibration films all came from 3 February 2016. The cutoff of 0.635028 exceeded even the highest July porous score of 0.604710. In that same ranking, allowing two of 57 comparison films to be flagged would permit at most four hits. Reaching 25 hits would cost at least 13 false alarms. These [retrospective ROC limits](DIAGNOSIS.md) were never used to set a threshold.

The 57 films in this fold came from five **other** days. The 14 film and four porous dates have no overlap. This data cannot resolve whether imaging conditions, specimens, or morphology caused the score shift. The analysis concerns image categories on [NFFA-EUROPE SEM v1.0](https://b2share.eudat.eu/records/qtq9v-ys023). It has no defect annotations or specimen-level validation.

## What changed

The original four [date folds](../v2/results/splits.csv) stay intact. Of 472 unique images, 352 have readable dates and enter scoring. The frozen ImageNet InceptionV3 encoder processes each image separately. The instrument strip is excluded. No calibration uses a held-out day, a porous image, or statistics computed across target images. This is a follow-up on known failures. The 352 images have already informed the research question.

- Following [work on SEM brightness variation](https://www.nature.com/articles/s41524-021-00616-3), test raw, histogram-equalized and 1st–99th percentile stretched inputs with global 5-NN. Also test maximum local distance at two resolutions. [Transform code](features.py)
- Inspired by [cross-conformal anomaly detection](https://arxiv.org/abs/2402.16388), rotate the remaining three folds. Two supply reference films, one supplies calibration films. Compare the original single rotation, pooled exceedance counts, equal weight per day and median rank. The median flags an image when at least two of three ranks are ≤0.05. Both reference banks and calibration sets change, so the improvement cannot be assigned to calibration alone. [Scoring code](compare.py)
- Use the same 0.05 rank boundary throughout. Useful recovery requires at least one July hit, at most 2/57 paired film errors, at least 61/121 overall hits and at most 23/231 overall film errors. Separately, a pooled 5% false-alarm budget allows **11** errors. These empirical aggregates have no guaranteed coverage under drift.

## What each rotation did

The three [raw rotations](results/rotations.csv) below use the same held-out images. Their distance scales can differ. The decision combines ranks without selecting a rotation from its test performance.

| Calibration fold | Film days | Calibration films | Distance cutoff | July hits / 50 | Film errors / 57 |
|---|---:|---:|---:|---:|---:|
| 0, original | 1 | 56 | 0.635028 | 0 | 0 |
| 1 | 4 | 60 | 0.510111 | 22 | 1 |
| 2 | 4 | 58 | 0.497546 | 27 | 1 |

## All 20 comparisons

Only **raw / median** and **percentile / median** met the useful recovery criteria. Both were exploratory. The latter recovered the most July images, with 21 hits in common with raw / median. It lost 13 hits on other days. The lowest overall false-alarm count was 12/231 (5.19%).

Other gains and losses compare the same 71 non-July porous images to the control. AUROC averages four within-fold values with equal weight. Single uses continuous distances. Aggregates use negative ranks, with half credit for ties. Day FPR gives each film day equal weight. [Full precision and ROC diagnostics](results/summary.csv)

| Input | Rule | July / 50 | FP / 57 | Other gained | Other lost | Hits / 121 | FP / 231 | AUROC | Day FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | single | 0 | 0 | 0 | 0 | 61 | 23 | 0.856 | 7.07% |
| raw | pooled | 10 | 0 | 0 | 26 | 45 | 12 | 0.875 | 1.53% |
| raw | balanced | 22 | 1 | 0 | 24 | 59 | 13 | 0.882 | 5.10% |
| raw | median | 22 | 1 | 0 | 3 | 80 | 19 | 0.875 | 8.93% |
| equalized | single | 1 | 0 | 0 | 19 | 43 | 22 | 0.824 | 5.01% |
| equalized | pooled | 7 | 0 | 0 | 40 | 28 | 14 | 0.846 | 1.79% |
| equalized | balanced | 22 | 0 | 0 | 33 | 50 | 18 | 0.852 | 2.30% |
| equalized | median | 25 | 1 | 0 | 33 | 53 | 16 | 0.850 | 5.56% |
| percentile | single | 0 | 0 | 0 | 4 | 57 | 21 | 0.833 | 4.40% |
| percentile | pooled | 4 | 0 | 0 | 34 | 31 | 12 | 0.866 | 1.53% |
| percentile | balanced | 23 | 0 | 0 | 30 | 54 | 12 | 0.872 | 1.53% |
| percentile | median | 26 | 1 | 0 | 13 | 74 | 17 | 0.864 | 6.61% |
| local_low | single | 1 | 1 | 2 | 36 | 28 | 29 | 0.745 | 8.39% |
| local_low | pooled | 6 | 2 | 1 | 48 | 20 | 15 | 0.761 | 2.68% |
| local_low | balanced | 23 | 2 | 1 | 36 | 49 | 24 | 0.764 | 5.43% |
| local_low | median | 18 | 2 | 1 | 44 | 36 | 13 | 0.766 | 2.42% |
| local_high | single | 1 | 0 | 3 | 27 | 38 | 23 | 0.822 | 7.60% |
| local_high | pooled | 5 | 0 | 1 | 39 | 28 | 14 | 0.837 | 4.01% |
| local_high | balanced | 11 | 1 | 3 | 35 | 40 | 17 | 0.835 | 4.86% |
| local_high | median | 8 | 0 | 3 | 35 | 37 | 14 | 0.826 | 4.16% |

## Where the trade-off shows up

Each cell gives hits and false alarms for that fold. The date identifies only the porous images. The film group has its own dates. [All 80 fold results](results/folds.csv) · [Counts by date](results/dates.csv)

| Porous day | Porous, films | Raw single | Equalized balanced, primary | Raw median | Percentile median |
|---|---:|---:|---:|---:|---:|
| 2014-11-12 | 9, 56 | 6, 12 | 5, 18 | 6, 12 | 6, 12 |
| 2015-08-06 | 21, 60 | 14, 9 | 1, 0 | 14, 6 | 9, 4 |
| 2014-11-07 | 41, 58 | 41, 2 | 22, 0 | 38, 0 | 33, 0 |
| 2015-07-01 | 50, 57 | 0, 0 | 22, 0 | 22, 1 | 26, 1 |

**The pooled and day-weighted conclusions differ.** Raw median lowered pooled film FPR from 9.96% to 8.23%, yet raised mean daily FPR from 7.07% to 8.93%. It removed three errors on a 35-image date and two on a 13-image date, then added one on 23 August 2013, which has only two films. Both median candidates still flagged 12/56 films from 3 February 2016 when that day was held out.

**Good ordering alone is insufficient.** High-resolution local scoring with date balancing achieved July-fold AUROC 0.966 and a retrospective ceiling of 38/50 at two film errors. At the fixed operating rule it found only 11/50 with one error and 40/121 overall. The ceiling cannot be reported as observed hits.

## Two failures worth keeping

- Eleven July images were missed by every strategy. The first in filename order is `L0_16fc617559ec7188bdf6daff5dfaae93.jpg`. Its raw single rank was 0.4912, raw median 0.1639 and percentile median 0.2623. All exceed 0.05. The full [July decision log](results/july.csv) includes every rank and filename.
- [SEM-01's original example](../REPORT.md), `L0_1033c2ad9d3c6cea920a488a14b06a9b.jpg`, was still missed by every global variant. Five local variants flagged it. Their overall counts remain below the control. Combining them after viewing these misses would require fresh validation.

## Decision for the next independent test

Keep raw median as the candidate for a new validation because it retained 58 of the 61 earlier hits and added 22. Retain raw single as control. If film false alarms must be ≤5%, **none qualify**. The present folds share training data. There are only four porous days, and the target day was selected after seeing SEM-02. Comparisons of 20 alternatives can overstate future gains.

Collect both categories on each new day with matched imaging settings, specimen and batch IDs, then withhold entire new days and specimens. Separate any known reference films used for same-day calibration from scored films. Report the no-reference and same-day-reference scenarios separately. Under the particular [hierarchical conformal quantile](https://arxiv.org/abs/2306.06342) considered in the [literature notes](PAPERS.md), even a finite nonrandomized 95% quantile needs at least 19 exchangeable calibration groups for a fixed model. These folds have only 9–13 source film days. This calculation gives a feasibility bound for that rule only.

[Reference banks](results/banks.csv) · [Component distances](results/components.csv) · [All decisions](results/decisions.csv) · [Input and feature hashes](results/design.json)
