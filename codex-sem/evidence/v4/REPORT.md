# SEM-04 · Nine persistent misses recovered, with a calendar failure

**A two-class distance ratio recovered 9 of 11 persistent misses and cut film errors from 19/231 to 4/231 in the original date folds.** It used labeled porous examples from other days. The two prespecified primary candidates both failed. The ratio was an exploratory comparison. Fitting only on dates before 2015 and testing on later images raised its film error rate to **53/136 (38.97%)**. No method tested in the calendar check kept the film error rate below 5% while matching the control's 40 porous hits.

![Counts in the original date folds and calendar test, followed by all 11 hard cases under four pairings](comparison.png)

[中文實驗紀錄](../LOG.md) · [Prior misses](CASES.md) · [Date distributions](SHIFT.md) · [Papers](PAPERS.md) · [Protocol](PROTOCOL.md) · [Verification](VERIFY.md) · [Replay](REPLAY.md)

## What the experiment measures

The [NFFA-EUROPE SEM v1.0](https://b2share.eudat.eu/records/qtq9v-ys023) labels denote two image categories. A flag is a hit on porous images and a false alarm on films. The images have no verified defect or specimen labels. All 14 film dates differ from the four porous dates. This confounds category with acquisition date, microscope settings and possibly sample identity.

The 11 cases were defined by all 20 SEM-03 strategies missing them on 1 July 2015. They are known failures, drawn from one day. In the original pairing the 57 test films came from other days. The study kept all 352 dated images, including previously flagged cases. The previous results informed the question, so reusing the images rules out an independent estimate of future performance.

The [original design](PROTOCOL.md) required a strategy to recover at least one hard case, find at least 22 July and 80 total porous images, and flag at most 11 of 231 films. All thresholds were fixed before SEM-04 scoring. Every test day and linked group was held out from its own reference and calibration sets. Film banks and calibration days rotated three ways. Only labeled arms used porous references from the other three days. Work distance, date, magnification and hard-case identity never entered the classifier as features.

## Did the representation remove date structure?

Excluding known linked views, a film's closest same-class neighbor came from its own day in 211/230 cases with the original vector, versus a 12.06% random reference. For porous views it was 107/118 versus 31.61%. With [new texture features](texture.py), the counts were still 208/230 and 104/118. All 91 within-film date pairs had positive empirical energy statistics using the old vector. The dates are shared across pairs. These are descriptive counts without independent-test significance. [Old feature analysis](SHIFT.md) · [New comparison](stress/clustering.csv)

We added spatial standard deviations to channel means from three frozen InceptionV3 layers. At the same 0.025 pooled rank boundary, texture fifth distance to films alone found 26/121 with four false alarms and **zero** hard-case recoveries. Dividing by the fifth distance to the porous class found 82/121 with the same four false alarms and nine recoveries. Access to labeled examples changed the problem substantially.

## What worked in the original pairing

| Score and decision | Hard / 11 | July / 50 | Hits / 121 | Errors / 231 | Film FPR | Pairings passing all joint criteria / 4 |
|---|---:|---:|---:|---:|---:|---:|
| SEM-03 raw median, control | 0 | 22 | 80 | 19 | 8.23% | 0 |
| Relative film distance, primary | 0 | 0 | 11 | 5 | 2.16% | 0 |
| Texture ridge with labels, primary | 7 | 24 | 92 | 14 | 6.06% | 3 |
| Class ratio, median 0.05 | 9 | 29 | 95 | 10 | 4.33% | 1 |
| Class ratio, pooled 0.05 | 10 | 33 | 89 | 11 | 4.76% | 2 |
| **Class ratio, pooled 0.025** | **9** | **26** | **82** | **4** | **1.73%** | **4** |

Five of 42 combinations qualified in the original pairing, all using labels. None of those five stayed below 5% in every fold. The most hard-case hits under the pooled film budget came from ratio with pooled 0.05. Its 11 errors rose to 14 and 13 on two other pairings. The prototype median at 0.05 recovered all 11 hard cases but produced 38 false alarms. No film-only strategy in the original pairing recovered even one of these 11.

[All 42 comparisons in Markdown](TABLES.md) · [All 168 summaries](results/summary.csv) · [Fold counts](results/folds.csv) · [Per-day counts](results/days.csv) · [Every decision](results/decisions.csv)

### Why keep the ratio at pooled rank 0.025 for further validation?

For each image, compute the fifth-nearest film distance divided by the fifth-nearest porous distance separately in three rotations. Count how many calibration films score at least as high in each rotation. Pool these counts, add one and divide by the total calibration count plus one. Flag at rank ≤0.025. This is an empirical rule, with no risk guarantee under date drift.

| Pairing offset | Hard hits / 11 | July / 50 | Total / 121 | Film errors / 231 | FPR | 2016-02-03 errors / 56 |
|---|---:|---:|---:|---:|---:|---:|
| 0, original | 9 | 26 | 82 | 4 | 1.73% | 4 |
| 1 | 8 | 37 | 90 | 7 | 3.03% | 5 |
| 2 | 9 | 38 | 90 | 6 | 2.60% | 3 |
| 3 | 10 | 36 | 85 | 9 | 3.90% | 7 |

This was the only rule to meet all joint criteria in all four pairings. We identified it after seeing outcomes. Pairings reuse the same images and are dependent. In every pairing the 56-film date exceeded 5%. Original-pairing AUROC averaged 0.946 across folds versus 0.875 for the control.

### What the headline counts hide

- Relative to the 80 old hits, **22 images were gained and 20 lost**. Gains included nine hard cases, four other July images and nine images from other dates. Nine other July images and eleven from other dates were lost. The net gain was only two. [Paired changes](stress/dated_counts.csv)
- Two hard images remained missed in the original pairing. Manifest row 389 scored 6/175 and row 433 scored 9/175. Row 433 was missed under every pairing. The earlier example at row 395, outside the hard 11, scored 14/175 and was also missed. [All hard-case ranks](results/hard.csv)
- All four film errors came from 3 February 2016. Three likely show an overlapping field at 150,000×, 200,000× and 300,000×. After scale and translation alignment the three pairwise correlations ranged from 0.933 to 0.976. A related 100,000× view was correctly excluded. This association does not establish a causal effect. Keep all four errors in the published count. [Image-level investigation](ERRORS.md)
- Refit after keeping one image per **previously known** linked field and the ratio found 80/118, including 9/11, with 4/230 film errors. This matches collapsing only at evaluation. The earlier linkage missed the newly suspected cross-magnification overlap. All these views shared a date, so remained on the same side of each split. [Refit check](FORWARD_CHECK.md)

## What failed when later references were unavailable

The main folds let references come from years later than the query. A [separate retrospective check](FORWARD_PLAN.md) used 95 early films from 2013 and 50 porous images from 2014. Three calibration folds had 35, 30 and 30 films. It then scored 71 porous images from 2015 and 136 films from 2015–2016. At most six film errors meet the 5% budget. This also changes reference composition and sample size. It does not isolate a causal time effect.

| Method | Hard / 11 | Hits / 71 | Errors / 136 | FPR |
|---|---:|---:|---:|---:|
| Raw median control | 1 | 40 | 43 | 31.62% |
| Relative film distance | 0 | 1 | 3 | 2.21% |
| Texture ridge | 9 | 64 | 61 | 44.85% |
| Class ratio | 11 | 70 | 53 | 38.97% |
| Ratio with nearer-porous majority | 8 | 53 | 27 | 19.85% |
| Local binary pattern ratio | 5 | 19 | 5 | 3.68% |
| Agreement of texture and local patterns | 5 | 19 | 4 | 2.94% |

**Threshold saturation.** Among the later images, 43 films and 68 porous images tied at the most extreme possible pooled rank, 1/96. A stricter cutoff on that rank alone cannot retain even one hit while meeting the six-error budget. The ratio's errors were concentrated on 2015-10-29 (4/31), 2016-02-03 (30/56), 2016-02-08 (11/16) and 2016-02-10 (8/17). [Scores](forward/scores.csv) · [Daily results](forward/days.csv) · [Independent recomputation](FORWARD_CHECK.md)

**Follow-up after seeing this failure.** We froze a [separate comparison](GUARD_PLAN.md) of local binary patterns and class-distance agreement. Requiring agreement removed 49 of 53 false alarms but lost 51 of 70 hits. On the original date pairing it produced zero film errors at only 31/121 hits. These low rates came at too high a cost. [Full trade-offs](guard/summary.csv) · [Check](GUARD_CHECK.md)

## Remaining evidence and decision

The [undated stress check](STRESS_PLAN.md) excluded an undated image linked to the dated set and collapsed two undated pairs. For the [retrospectively added ratio](STRESS_ADDENDUM.md), the four original fold models each flagged 0–2 of the same 71 film fields and found 23–26 of the same 46 porous fields. These images had appeared in SEM-01. They cannot substitute for fresh data. [All four models](stress/undated_counts.csv) · [Verification](STRESS_CHECK.md)

Carry the ratio and the old control into an independent study. Keep the 0.025 rule frozen. Collect both classes on each date with specimen IDs and matched magnification and detector settings. Hold out complete specimens, acquisitions and later dates. If daily reference films are available, separate those from test films and report that setting independently. A blanket 5% false-alarm claim, production readiness and defect detection accuracy are unsupported.
