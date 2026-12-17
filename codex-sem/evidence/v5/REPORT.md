# SEM-05 · What happens when the reference images are older?

**Neither primary method kept 40 porous hits with fewer than 5% film errors.** The local darkness score kept 44 hits with 23 errors. The multiscale texture representation reduced errors to three but kept just 18 hits. Those three errors all came from one acquisition day.

![Fixed and sequential comparisons, with per-day denominators](comparison.png)

## What was tested

The [source data](https://b2share.eudat.eu/records/qtq9v-ys023) provide image categories. Following the [recorded design](PROTOCOL.md), I used only the 95 films from eight 2013 dates and 50 porous images from two 2014 dates as the initial reference and calibration pool. The later set contains 71 porous images on two days and 136 films on six different days. All 11 cases missed by every SEM-03 method were taken on the first later day. The later set was already examined in previous rounds. This comparison is retrospective.

I removed the printed instrument strip. Each crop stayed with its parent image. The frozen texture encoder produced 6,208 features per view. The pyramid pooled the original field, four quadrants and sixteen smaller cells, giving each level equal weight. The classification score compared the fifth closest film with the fifth closest porous image. The anchor rule put the boundary partway between the upper tail of calibration films and the center of early porous dates, always withholding the positive query's own date from its neighbors. The local darkness method instead used grayscale closing at three scales and film calibration alone.

## Fixed library

The reference operating point comes from the [earlier calendar test](../v4/forward/summary.csv). The joint target is at least 40/71 hits and at most 6/136 errors. Seven film errors would already be 5.15%.

| Method | Hits /71 | Film errors /136 | Film error rate | Worst film day | Prior 11 hit | July hits /50 |
|---|---:|---:|---:|---:|---:|---:|
| SEM-03 reference | 40 | 43 | 31.62% | 51.79% | 1 | 28 |
| SEM-04 texture rank | 70 | 53 | 38.97% | 68.75% | 11 | 49 |
| **Local darkness rank** | **44** | **23** | **16.91%** | **53.85%** | **9** | **26** |
| **Pyramid anchor** | **18** | **3** | **2.21%** | **5.36%** | **5** | **8** |
| Texture anchor | 26 | 3 | 2.21% | 5.36% | 2 | 16 |
| Broad darkness rank | 23 | 5 | 3.68% | 30.77% | 1 | 3 |

[All 15 methods in both settings](results/summary.csv) · [Daily results](results/days.csv) · [Decisions](results/decisions.csv) · [Calibration](results/calibration.csv)

In the historical pairing, references may be from later dates. The old texture rank was the only method meeting that pairing's joint criteria, with 82/121 hits and 4/231 errors. The pyramid rank had higher AUROC (0.979 versus 0.946) but fewer hits (63) and more errors (10) at the fixed operating rule. These two settings differ in both reference composition and sample size.

## Why a threshold change is insufficient

- **Saturated rank.** 68 porous images and 43 films shared the best possible texture rank, 1/96. A cutoff on that rank can keep the whole group or discard it. It cannot separate the cases. [Tie audit](SATURATION.md)
- **Ordering.** Even allowing hindsight and any single threshold on each of the 27 calendar method and rule combinations from the main study and scale comparisons, the largest observed yield at six errors was 36/71, for the texture anchor score. Its actual fixed rule found 26. This diagnostic uses later labels only for scoring. It is specific to these rankings and says nothing about an untested representation. [Scale comparisons](match/summary.csv) · [Independent calculation](MATCH_CHECK.md)
- **The cost of focusing on 11 cases.** The pyramid anchor recovered five of them, compared with two for the original texture anchor. Across the other 39 July images the counts fell from 14 to three. Image 315 would require accepting at least 16 film errors under either anchor ordering. [Every case](CASES.md)
- **Acquisition differences.** The median printed magnification of early porous images was 25,000×, compared with 250× later. Even after digital zoom, 66/71 later porous images lacked five film references within a factor of two in pixel spacing in at least one rotation. Selecting relative zoom by printed scale yielded 0 hits and two film errors under the anchor rule. Voltage, material and date are entangled. [Transcription](MAGNIFICATION.md) · [Coverage](SUPPORT.md) · [Scale method](MATCH.md)

## What changed when more labels became available?

Simulating access to complete labels after every acquisition day raised the texture anchor from 26 hits and three errors to **35 hits and four errors** (2.94%). All nine gains occurred on the second porous day. The worst film day had 1/16 errors (6.25%). The first day's 11 cases had no earlier feedback available. No observed feedback policy met both targets. [Chronological replay](STREAM.md)

The result also depended on individual source days. Removing five films from 2013-11-21 raised the pyramid anchor's errors from 3 to 18. Removing 2013-12-04 left just one of its five prior-case hits. Of the 40 planned omissions across four rules, 34 were calculable and none reached both goals. The other six lacked a required calibration group or a second porous source date. [Source omissions and date mixtures](DAY_EFFECTS.md)

## Do the three errors represent three independent failures?

The texture anchor flagged IDs 7, 169 and 281. A translation search at their printed relative scales found similar fine structure across all three. The pyramid anchor replaced 169 with 254, whose details aligned poorly with the other three. Five pairs crossing the time boundary also looked similar in brightness. Their median correlation in the outer area fell to 0.015 after removing local brightness. There is no verified specimen identity. All image counts remain unchanged. [Field comparison](FIELDS.md) · [Orientation control and individual examples](DETAIL.md)

## A brightness correction that failed

A uniform shift of −20 and +20 gray levels produced 49 changed decisions across 414 paired tests with the local score. Changing just its normalization term reproduced all 49 flips. I then tested one exploratory change. Dividing by the 95th–5th percentile range reduced the flip count to five but lost 41 of the original 44 porous hits. It flagged six films and found only three porous images. I rejected that correction. [Mechanism](BRIGHTNESS.md) · [Paired controls](RANGE.md)

## What happens when the image changes?

I kept all reference images and cutoffs fixed and changed only the 207 later queries. The four rules gave the original 828 decisions on the unmodified control. Across the other six conditions, at least one decision changed for 24 originals with the texture rank, 54 with local darkness, 20 with the texture anchor and 18 with the pyramid anchor. None of the 28 condition–rule pairs met both count limits.

| Query image | Texture anchor, hits / film errors | Pyramid anchor, hits / film errors | Pyramid hits on the prior 11 |
|---|---:|---:|---:|
| Unchanged | 26 / 3 | 18 / 3 | 5 |
| −20 gray levels | 25 / 3 | 16 / 4 | 5 |
| +20 gray levels | 28 / 2 | 20 / 3 | 5 |
| Gamma 0.8 | 26 / 3 | 18 / 3 | 5 |
| Gamma 1.25 | 26 / 3 | 18 / 4 | 4 |
| Gaussian blur, radius 1.5 px | 25 / 3 | 8 / 3 | 0 |
| Rotate 180° | 21 / 3 | 16 / 6 | 2 |

Blur cost the pyramid 11 hits and gained one, losing all five previously recovered cases including ID 389. One film error disappeared and another appeared. With rotation, the native anchor lost ten hits, gained five and exchanged one film error for another. Both examples illustrate how unchanged error counts conceal different decisions. These manipulations measure sensitivity on existing images. They do not establish how an actual instrument will shift. I kept the original input for the [next round](../v6/PROTOCOL.md).

[Every paired count and case](STRESS_TABLES.md) · [Daily flips](stability/days.csv) · [Offline verification](STRESS_AUDIT.md)

## What these results support

The comparison documents how the same rules behave on these acquisition days. The collection does not identify independent specimens or batches, and no day contains both categories. The case labels support image-category evaluation only. Prospective evidence would require previously unseen days with both categories, comparable acquisition conditions and specimen identifiers. A reference slide used for calibration would need to be separated from the images counted for evaluation.

[Reproduce](REPLAY.md) · [Methods and literature](PAPERS.md) · [Implementation log](DEVELOPMENT.md) · [Protocol for additional checks](FOLLOW_UP.md) · [Project log](../LOG.md)
