# SEM-02 · When the capture day changes

**The strongest warning came from a day with no detections.** Higher-resolution global 5-NN flagged 41/41 porous images from 7 November 2014 and 0/50 from 1 July 2015. Both folds used the same rule for calibration. Their different film references, calibration days and test images make the cause uncertain.

![Mean and per-fold AUROC with counts for all eight methods](comparison.png)

## What changed

[The audit](AUDIT.md) found that two SEM-01 images in validation and test differed only in rows 600–671. The rest of the grayscale field was identical. All 44 test films with a readable date shared that date with training films. Original filenames and whole-file hashes did not catch this dependence. The original point estimates remain historical results.

The revised experiment takes a wide strip above the instrument bars. It keeps related fields together and holds out entire dates. A frozen ImageNet encoder embeds each image independently. Only training films enter the reference bank. Each autoencoder is trained for 15 fixed epochs, with a separate film fold for calibration. See the [initial plan](PROTOCOL.md), [pre-score amendment](AMENDMENT.md), [date audit](DATES.md) and [literature review](PAPERS.md).

## All methods on held-out dates

Each AUROC is an equal-weight mean of four within-fold values. The day-weighted sensitivity calculation gives every pair of film and porous dates equal weight inside each fold. Counts pool the 121 porous images and 231 films, each tested once per method.

| Method | AUROC | Day-weighted | Porous flagged | Films flagged in error | ROC recall at ≤5% FPR¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Brightness and contrast, center | .753 | .761 | 32 | 16 | 38.5% |
| Brightness and contrast, wide | .776 | .787 | 32 | 16 | 44.9% |
| Autoencoder, mean tile error | .841 | .836 | 16 | 25 | 52.6% |
| Autoencoder, maximum tile error | .854 | .852 | 19 | 25 | 54.5% |
| Global 5-NN, matched input | .796 | .801 | 39 | 22 | 36.6% |
| Global 5-NN, higher resolution | .856 | .853 | 61 | 23 | 48.8% |
| Local 1-NN, mean distance | .774 | .785 | 37 | 23 | 40.8% |
| Local 1-NN, maximum distance | .745 | .759 | 28 | 29 | 37.1% |

¹ The last column measures the best observed recall on the test ROC within that false-positive budget, averaged across folds. It is a ranking diagnostic. No test-derived cutoff was used to make predictions. Counts use film calibration ranks only. **Every method exceeded 5% pooled film false positives.** The calibration target did not transfer reliably between days.

### Prespecified comparison and ablations

- At the same 128×64 input, global 5-NN trailed mean autoencoder error by 0.0446 AUROC on average. Fold differences were −0.157, −0.159, +0.056 and +0.082. The range spans both directions. Separate calibration gave 5-NN 39 hits and 22 false alarms versus 16 and 25 for mean error.
- Going directly from the raw strip to 384×192 instead of first reducing it to 128×64 improved global 5-NN by 0.0593 on average, with one fold worse. The .856 estimate is only .0012 above maximum autoencoder error, on a different input resolution. There is no established winner.
- The wider brightness baseline gained .0234 in mean AUROC but had identical aggregate hit and false-alarm counts. Switching AE from mean to maximum error gained .0136. Switching local nearest-neighbor pooling from mean to maximum lost .0293. The local method uses eight spatial bins from InceptionV3 mixed7. It omits PatchCore's coreset, multilevel features and reweighting.
- Removing the pre-identified green-box image from the test summary changed matched 5-NN from .79634 to .79573. Higher-resolution 5-NN remained .85568. This single exclusion cannot rule out other artifacts.

### Why the evaluation design matters

On the **same 352 eligible images**, holding only similar fields together gave higher-resolution 5-NN .967 AUROC and 87 hits with 9 false alarms. Holding dates together too gave .856 and 61 hits with 23 false alarms. For matched 5-NN the estimates were .906 and .796. The wide brightness baseline went the other way, .729 to .776. Fold compositions change, so the gap cannot be attributed solely to leakage. Do not compare these numbers directly with SEM-01's different cohort and task split.

### The failed day

| Held-out porous date | Film calibration count | Higher-resolution 5-NN cutoff | Porous hits | Film false alarms |
| --- | ---: | ---: | ---: | ---: |
| 2014-11-12 | 60 | .510273 | 6/9 | 12/56 |
| 2015-08-06 | 58 | .474674 | 14/21 | 9/60 |
| 2014-11-07 | 57 | .484971 | 41/41 | 2/58 |
| 2015-07-01 | 56 | .635028 | 0/50 | 0/57 |

The last fold calibrated on 56 films all dated 2016-02-03. Its highest porous score was .604710, below .635028. Thus all 50 missed even though the fold AUROC was .799. In the reverse role, that same film date accounted for all 25 mean-AE false alarms. A high AUROC cannot establish a transferable cutoff.

The [original miss](../results/failure.json) was in the failed July fold. All eight methods missed it again. Wider framing alone did not fix that example. The four [lowest-score matched 5-NN misses](results/failures.json) were selected by the recorded rule. No cutoff or score direction changed after evaluation.

## Remaining uncertainty

Only 352/472 images had readable dates. Unknown dates excluded 72 films and 48 porous images. All 14 film dates differ from all four porous dates. Acquisition conditions, preparation and sample morphology can be confounded even when the bar is absent. The folds share training data and include only four distinct positive dates. These are exploratory category-level results with no defect labels, specimen identity or independent external test.

**The next decisive check** would acquire both categories on each of several new days, keep specimen and batch IDs and instrument settings, and reserve entire unseen specimens and days before any model or threshold choice. The present data cannot supply that evidence.

[Scores and flags](results/predictions.csv) · [Fold metrics](results/folds.csv) · [Calibration cutoffs](results/cutoffs.csv) · [Split manifest](results/splits.csv) · [Verification](VERIFY.md) · [Chinese log](../LOG.md)
