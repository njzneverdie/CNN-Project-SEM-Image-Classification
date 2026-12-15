# SEM-05 · Calendar transfer and scale sensitivity

Locked on 15 December 2026 in Los Angeles, before SEM-05 feature extraction or prediction. The 2015–2016 images, labels and SEM-04 failures were already visible. A montage of earlier and later days, old rank ties and the prior magnification investigation informed the hypotheses. All results are retrospective. No new model weights, data, target-day batch statistics or threshold selection from test labels. This study compares image categories. Bright cracks and dark depressions are not verified defects or segmented pores.

## Question and budgets

**Can a fixed rule retain at least 40/71 porous hits with strictly fewer than 5% film errors (at most 6/136) in the calendar test?** Keep the [SEM-04 calendar roles](../v4/forward/roles.csv). Eight early film dates from 2013 supply 95 reference/calibration films. Two porous dates from 2014 supply 50 labeled references to supervised arms only. The test consists of 71 porous images on two 2015 days and 136 films on six later days. No day contains both labels. Never use future films as references to decide earlier images. The separately named historical pairing below is a retrospective comparator only.

Retain all denominators, including ambiguous fields. Record TP, FN, FP, TN, day-level hits and errors, worst film day, mean film-day error rate, hits on the 11 previously missed July cases and 50 July images, and number of gains and losses from the same fourth-round ratio. Require at least 40 hits as above, and check separately whether each individual film day is under 5%. Show AUROC and the retrospective ceiling at the six-error budget with ties intact. Do not convert the ceiling into a cutoff. The pooled rate estimates no guarantee under shift.

As a sensitivity check run the same methods on the fixed SEM-04 offset-0 pairing with 352 unique dated images. Its stricter joint check requires at least 80/121 hits, ≤11/231 film errors, ≥22/50 July hits and ≥1/11 persistent misses. Do not combine subjects between protocols.

## Fixed inputs

Use the 1,023 × 512 grayscale field at x = [0,1023), y = [32,544), excluding the printed instrument strip. Preserve all source hashes and the reviewed SEM-02 date folds. No scale metadata enters these methods. Use the same Euclidean fifth neighbor, frozen ImageNet InceptionV3 without its classifier, mixed2, mixed7 and mixed10 mean and population standard deviation with per-block L2 normalization as SEM-04. Never let a crop leave its parent image.

1. **texture** uses the exact SEM-04 texture vector on the 384 × 192 input. Log of the fifth film distance divided by the fifth porous distance gives a continuous score. Require the old pooled decisions to match exactly.
2. **pyramid** keeps that vector plus four non-overlapping quadrants of a 1,024 × 512 Lanczos resampling of the original field, and all 16 non-overlapping cells of its 4 × 4 grid. Each subfield is resized to 384 × 192. At each of the three zoom levels, average the unit vectors and renormalize. Average the three levels equally and renormalize before the same log-distance ratio. No patch is a separate observation. Digital zoom measures field-of-view sensitivity. It does not restore lost resolution or equate physical scales.
3. **dark** is the fraction of pixels on the 384 × 192 input strictly below half of the image's 95th intensity percentile. It is a film-only intensity control.
4. **thick** averages squared positive darkness relative to that same white point over valid square box averages with widths 3, 9 and 27, then equally over scales. Darkness is max(0, 1 − box mean / max(white point, 1)). This checks whether larger dark regions survive averaging over neighborhoods.
5. **local** measures multi-scale dark structure relative to a local background. At each of the same three box widths, compute the grayscale closing of the averaged image with a square of width 5 times the box width, using edge replication. Take the mean squared positive closing residual divided by the squared white point (floor 1), then average the three means. Treat no dark pixels as a zero score. No component labels are inferred.

Use NumPy float64 for the scalar scores including separable sliding maxima/minima. All grayscale transformations use only the query image. A real magnification audit runs independently, including transcription uncertainty and source coverage.

## Fixed decisions

Each calendar query is scored in three rotations. One early film fold calibrates (n = 35, 30, 30). Remaining early films supply the reference bank. The historical pairing uses its native three rotations. For a per-image scalar score the bank has no effect. The following are the only three operating rules for each of the five scores.

- **rank** uses (1 + sum of calibration scores ≥ query within their rotations, counted as observations) / (1 + sum of calibration counts) ≤ 0.025. This preserves the old saturated rank as a control. Use the negative rank for AUROC.
- **margin** subtracts the maximum calibration-film score from the query in each rotation, then divides by the calibration interquartile range (floor 1e−12). Flag only when the median of the three signed margins is strictly positive. This preserves ordering past the source maximum. It is a heuristic extrapolation.
- **anchor** starts at the calibration-film 95th percentile. Compute a positive anchor as the equally weighted average of the medians of scores from each permissible source porous date. For every such positive query exclude its entire day from the positive reference bank. The operational boundary is halfway from the film percentile to the higher of that percentile and the positive anchor. Use the same scaled median and strict sign rule as margin. The anchor always uses both classes, including for scalar scores.

Use linearly interpolated NumPy percentiles. Neither all-test normalization nor fitting on target-day labels is allowed. Report all 15 combinations. Primary film-only candidate is **local / rank**. Primary supervised candidate is **pyramid / anchor**. All others are exploratory. No new per-method choices after labels are seen. Compute scalar scores and the frozen old texture arm while extracting zoom-level features. Keep partial outputs clearly separated. Verification must reconstruct all roles and equations, maintain agreement with historic controls and separately document any change from this plan.
