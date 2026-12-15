# What failed on the held-out images?

The autoencoder ranked porous images above films more often in this sample. Its higher point estimate came with considerable uncertainty. At the prespecified cutoffs it missed **106 of 169** porous images and misclassified **12 of 61** films. These scores would miss too many porous images to serve as a reliable screen in this setting.

![ROC curves, operating points, counts and the exact selected input](comparison.png)

## Reading the comparison

There are 10,309 possible pairs consisting of one porous image and one film. AUROC measures the fraction in which the porous image has a higher score, allowing half credit for ties. Each point on the curves represents a possible cutoff. Only the large dots correspond to the decisions made using validation data.

| Method | Cutoff, strict > | TP | FN | FP | TN | Porous recall | Film false-positive rate | Image AUROC and 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Brightness + contrast | 7.716499 | 40 | 129 | 0 | 61 | 23.7% | 0.0% | 0.689 [0.620, 0.754] |
| Autoencoder | 0.012446 | 63 | 106 | 12 | 49 | 37.3% | 19.7% | 0.724 [0.642, 0.800] |

Cutoffs are rounded for display. [Exact values](results/lock.json) · [All scores](results/scores.csv) · [Metrics](results/metrics.json).

- Both cutoffs flagged 3/61 validation films. On held-out films these counts changed to 0 and 12. A quantile on a small calibration sample provides no guarantee of a fixed false-positive rate on new images.
- Of 169 porous images, both methods flagged 23, only the autoencoder flagged 40, only the baseline flagged 17, and both missed 89. The net gain of 23 masks the 17 cases picked up by the baseline alone.
- The paired difference in AUROC was +0.0347, with a 95% interval of −0.0653 to +0.1322. The interval spans zero. Resampling used 2,000 within-class draws of images with replacement, sharing indices across methods. It conditions on this training run and assumes independent images. It omits uncertainty from refitting, acquisition clusters and seed choice.

## The failure chosen by the rule

[Porous_Sponge/L0_1033c2ad9d3c6cea920a488a14b06a9b.jpg](results/failure.json) had the lowest reconstruction error among the missed porous images. The autoencoder gave **0.000389** against **0.012446**. The baseline gave **2.339** against **7.716**. Neither score crossed its own threshold.

On inspection of the original 1024 × 768 frame, the textured structure lies largely on the left. The 614 × 614 crop spans x = 205–818, y = 77–690, using zero-based coordinates. It removes much of that structure. A small part of the bottom annotation region also survives. The displayed 128 × 128 model input is predominantly smooth. A low mean reconstruction error can coexist with the porous image label. The archive label applies to the full image, and there is no label for this crop.

This is a plausible failure mechanism from visual inspection. No crop ablation was performed. I kept the original crop, scores and thresholds after inspecting the miss. To inspect the source, open the path above relative to the downloaded data directory. The figure script checks its SHA-256 before displaying the model input.

## Boundaries and attribution

The method tests separation of two categories in a previously studied archive. Neither category establishes quality or damage. Specimen identity, deposition batch and acquisition series were unavailable for grouping. The crop can discard discriminating structure and retain instrument artifacts. No ten-class, cross-batch, cross-instrument or pixel-level claim follows.

[Protocol](PROTOCOL.md) · [Validation](results/validation.csv) · [Training history](results/epochs.csv) · [Verification](CHECKS.md) · [Experiment log](LOG.md)

Image source and credit under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) per the [record metadata](https://b2share.eudat.eu/api/records/qtq9v-ys023) — Rossella Aversa, Mohammad Hadi Modarres, Stefano Cozzini and Regina Ciancio (2018), [NFFA-EUROPE SEM v1.0](https://b2share.eudat.eu/records/qtq9v-ys023). Grayscale, center-cropped, resized and enlarged for display.
